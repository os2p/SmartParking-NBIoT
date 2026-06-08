from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class HuaweiIoTDAError(RuntimeError):
    pass


_DEVICE_TOKEN: str | None = None
_DEVICE_TOKEN_EXPIRES_AT = 0.0


def _disable_proxy_for_iotda() -> None:
    for name in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ]:
        os.environ.pop(name, None)
    host = os.environ.get("HUAWEI_IOTDA_ENDPOINT", "").replace("https://", "").replace("http://", "").split("/")[0]
    no_proxy_items = ["localhost", "127.0.0.1"]
    if host:
        no_proxy_items.append(host)
    os.environ["NO_PROXY"] = ",".join(no_proxy_items)
    os.environ["no_proxy"] = os.environ["NO_PROXY"]


def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise HuaweiIoTDAError(f"missing environment variable: {name}")
    return value


def _device_endpoint() -> str:
    endpoint = (
        os.environ.get("HUAWEI_DEVICE_ENDPOINT")
        or os.environ.get("HUAWEI_IOTDA_DEVICE_ENDPOINT")
        or os.environ.get("HUAWEI_IOTDA_ENDPOINT", "").replace("iotda-app", "iotda-device")
    )
    endpoint = endpoint.strip().rstrip("/")
    if not endpoint:
        raise HuaweiIoTDAError("missing environment variable: HUAWEI_DEVICE_ENDPOINT")
    if not endpoint.startswith(("http://", "https://")):
        endpoint = f"https://{endpoint}"
    return endpoint


def _request_json(method: str, url: str, **kwargs: Any) -> dict[str, Any]:
    _disable_proxy_for_iotda()

    payload = kwargs.pop("json", None)
    headers = dict(kwargs.pop("headers", {}) or {})
    if kwargs:
        raise HuaweiIoTDAError(f"unsupported request options: {sorted(kwargs)}")

    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers.setdefault("Content-Type", "application/json")

    request = Request(url=url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=10) as response:
            content = response.read()
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise HuaweiIoTDAError(f"device API failed: HTTP {exc.code} {body}") from exc
    except URLError as exc:
        raise HuaweiIoTDAError(f"device API connection failed: {exc.reason}") from exc

    if not content:
        return {}
    return json.loads(content.decode("utf-8"))


def _signed_device_password(secret: str, timestamp: str) -> str:
    return hmac.new(timestamp.encode("utf-8"), secret.encode("utf-8"), hashlib.sha256).hexdigest()


def _device_access_token() -> str:
    global _DEVICE_TOKEN, _DEVICE_TOKEN_EXPIRES_AT

    if _DEVICE_TOKEN and time.time() < _DEVICE_TOKEN_EXPIRES_AT - 60:
        return _DEVICE_TOKEN

    device_id = _required_env("HUAWEI_DEVICE_ID")
    device_secret = _required_env("HUAWEI_DEVICE_SECRET")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H")
    body = {
        "device_id": device_id,
        "sign_type": 0,
        "timestamp": timestamp,
        "password": _signed_device_password(device_secret, timestamp),
    }
    data = _request_json("POST", f"{_device_endpoint()}/v5/device-auth", json=body)
    token = data.get("access_token")
    if not token:
        raise HuaweiIoTDAError(f"device auth response missing access_token: {data}")

    _DEVICE_TOKEN = token
    _DEVICE_TOKEN_EXPIRES_AT = time.time() + int(data.get("expires_in", 3600))
    return token


@lru_cache(maxsize=1)
def _client():
    try:
        from huaweicloudsdkcore.auth.credentials import BasicCredentials, DerivedCredentials
        from huaweicloudsdkcore.region.region import Region as CoreRegion
        from huaweicloudsdkiotda.v5 import IoTDAClient
    except ImportError as exc:
        raise HuaweiIoTDAError("Huawei Cloud SDK is not installed") from exc

    ak = _required_env("CLOUD_SDK_AK")
    sk = _required_env("CLOUD_SDK_SK")
    project_id = _required_env("HUAWEI_PROJECT_ID")
    endpoint = _required_env("HUAWEI_IOTDA_ENDPOINT")
    region = os.environ.get("HUAWEI_IOTDA_REGION", "cn-north-4")

    credentials = BasicCredentials(ak, sk, project_id).with_derived_predicate(
        DerivedCredentials.get_default_derived_predicate()
    )

    return (
        IoTDAClient.new_builder()
        .with_credentials(credentials)
        .with_region(CoreRegion(id=region, endpoint=endpoint))
        .build()
    )


def _response_to_dict(response: Any) -> dict[str, Any]:
    if hasattr(response, "to_dict"):
        return response.to_dict()
    return {"response": str(response)}


def _clean_paras(paras: dict[str, Any]) -> dict[str, Any]:
    return {key: ("" if value is None else value) for key, value in paras.items()}


def report_device_properties(parking_properties: dict[str, Any], csq: int | None = None) -> dict[str, Any]:
    """Report ParkingService properties as the device, so the IoTDA shadow updates."""
    device_id = _required_env("HUAWEI_DEVICE_ID")
    token = _device_access_token()
    network_csq = csq
    if network_csq is None:
        network_csq = int(os.environ.get("HUAWEI_DEFAULT_CSQ", "24"))

    services = [
        {
            "service_id": "ParkingService",
            "properties": _clean_paras(parking_properties),
        },
        {
            "service_id": "NetworkService",
            "properties": {"csq": network_csq},
        },
    ]
    return _request_json(
        "POST",
        f"{_device_endpoint()}/v5/devices/{device_id}/sys/properties/report",
        headers={"access_token": token, "Content-Type": "application/json"},
        json={"services": services},
    )


def send_async_command(service_id: str, command_name: str, paras: dict[str, Any]) -> dict[str, Any]:
    _disable_proxy_for_iotda()
    try:
        from huaweicloudsdkiotda.v5 import AsyncDeviceCommandRequest, CreateAsyncCommandRequest
    except ImportError as exc:
        raise HuaweiIoTDAError("Huawei Cloud SDK is not installed") from exc

    request = CreateAsyncCommandRequest()
    request.device_id = _required_env("HUAWEI_DEVICE_ID")
    request.body = AsyncDeviceCommandRequest(
        service_id=service_id,
        command_name=command_name,
        paras=_clean_paras(paras),
        send_strategy="immediately",
        expire_time=0,
    )
    return _response_to_dict(_client().create_async_command(request))


def sync_parking_state(paras: dict[str, Any]) -> dict[str, Any]:
    return send_async_command("ParkingService", "SYNC_PARKING_STATE", paras)


def show_message(
    line1: str,
    line2: str,
    message_type: str = "info",
    ttl_seconds: int = 5,
) -> dict[str, Any]:
    return send_async_command(
        "DisplayService",
        "SHOW_MESSAGE",
        {
            "line1": line1,
            "line2": line2,
            "message_type": message_type,
            "ttl_seconds": ttl_seconds,
        },
    )
