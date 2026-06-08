/*
 * Smart Parking Huawei IoTDA JavaScript codec.
 *
 * Upload frame, device -> cloud:
 * A5 01 total free occupied fee csq
 *      event_len event_ascii mode_len mode_ascii space_len space_ascii
 *      plate_len plate_ascii bill_len bill_ascii time_len time_ascii
 *
 * Downlink command, cloud -> device:
 * A5 81 message_type_len message_type_ascii ttl line1_len line1_ascii line2_len line2_ascii
 * A5 82 total free occupied fee event_len event_ascii mode_len mode_ascii
 *      space_len space_ascii plate_len plate_ascii bill_len bill_ascii time_len time_ascii
 *
 * Command response, device -> cloud:
 * A5 03 command_code result_code result_msg_len result_msg_ascii
 */

function decode(payload, topic) {
    var bytes = normalizePayload(payload);
    if (bytes.length < 2 || bytes[0] !== 0xA5) {
        return JSON.stringify(errorReport("bad_frame", "invalid frame header"));
    }

    if (bytes[1] === 0x01) {
        return JSON.stringify(decodePropertiesReport(bytes));
    }

    if (bytes[1] === 0x03) {
        return JSON.stringify(decodeCommandResponse(bytes, topic));
    }

    return JSON.stringify(errorReport("unknown_frame", "unsupported frame type " + bytes[1]));
}

function encode(json) {
    var obj = typeof json === "string" ? JSON.parse(json) : json;
    var commandName = obj.command_name || obj.commandName || obj.cmd || "";
    var paras = obj.paras || {};

    if (commandName === "SHOW_MESSAGE") {
        return encodeShowMessage(paras);
    }

    if (commandName === "SYNC_PARKING_STATE") {
        return encodeSyncParkingState(paras);
    }

    return [0xA5, 0xFF];
}

function decodePropertiesReport(bytes) {
    var offset = 2;
    ensureLength(bytes, offset + 7);

    var totalSpaces = readU8(bytes, offset++);
    var freeCount = readU8(bytes, offset++);
    var occupiedCount = readU8(bytes, offset++);
    var fee = readU16(bytes, offset); offset += 2;
    var csq = readU8(bytes, offset++);

    var eventResult = readVarString(bytes, offset);
    var lastEvent = eventResult.value || "none";
    offset = eventResult.offset;

    var modeResult = readVarString(bytes, offset);
    var recognitionMode = modeResult.value || "entry";
    offset = modeResult.offset;

    var lastSpaceResult = readVarString(bytes, offset);
    var lastSpace = lastSpaceResult.value;
    offset = lastSpaceResult.offset;

    var plateResult = readVarString(bytes, offset);
    var lastPlate = plateResult.value;
    offset = plateResult.offset;

    var billResult = readVarString(bytes, offset);
    var billStatus = billResult.value || "none";
    offset = billResult.offset;

    var timeResult = readVarString(bytes, offset);
    var serverTime = timeResult.value;

    var parkingProperties = {
        total_spaces: totalSpaces,
        free_count: freeCount,
        occupied_count: occupiedCount,
        last_event: lastEvent,
        recognition_mode: recognitionMode,
        last_space: lastSpace,
        last_plate: lastPlate,
        fee: fee,
        bill_status: billStatus,
        server_time: serverTime
    };

    var networkProperties = {
        csq: csq,
        rssi: csqToRssi(csq),
        network_status: csq === 99 ? "error" : "online"
    };

    return {
        msg_type: "properties_report",
        services: [
            {
                service_id: "ParkingService",
                properties: parkingProperties
            },
            {
                service_id: "NetworkService",
                properties: networkProperties
            }
        ]
    };
}

function decodeCommandResponse(bytes, topic) {
    ensureLength(bytes, 5);
    var commandCode = readU8(bytes, 2);
    var resultCode = readU8(bytes, 3);
    var msgResult = readVarString(bytes, 4);
    var commandName = commandNameFromCode(commandCode);
    var requestId = requestIdFromTopic(topic);

    if (commandName === "SYNC_PARKING_STATE") {
        return {
            msg_type: "command_response",
            request_id: requestId,
            result_code: resultCode,
            command_name: "SYNC_PARKING_STATE",
            service_id: "ParkingService",
            response_name: "SYNC_PARKING_STATE_RESULT",
            paras: {
                sync_result: resultCode === 0 ? "ok" : "error",
                result_msg: msgResult.value
            }
        };
    }

    return {
        msg_type: "command_response",
        request_id: requestId,
        result_code: resultCode,
        command_name: "SHOW_MESSAGE",
        service_id: "DisplayService",
        response_name: "SHOW_MESSAGE_RESULT",
        paras: {
            result_code: resultCode,
            result_msg: msgResult.value
        }
    };
}

function encodeShowMessage(paras) {
    var messageType = asciiBytes(String(paras.message_type || "info"));
    var ttl = clamp(toInt(paras.ttl_seconds, 5), 1, 60);
    var line1 = asciiBytes(String(paras.line1 || ""));
    var line2 = asciiBytes(String(paras.line2 || ""));

    var payload = [0xA5, 0x81];
    payload = payload.concat(bufferU8(messageType.length), messageType);
    payload = payload.concat(bufferU8(ttl));
    payload = payload.concat(bufferU8(line1.length), line1);
    payload = payload.concat(bufferU8(line2.length), line2);
    return payload;
}

function encodeSyncParkingState(paras) {
    var lastEvent = asciiBytes(String(paras.last_event || "none"));
    var recognitionMode = asciiBytes(String(paras.recognition_mode || "entry"));
    var lastSpace = asciiBytes(String(paras.last_space || ""));
    var plate = asciiBytes(String(paras.last_plate || ""));
    var billStatus = asciiBytes(String(paras.bill_status || "none"));
    var serverTime = asciiBytes(String(paras.server_time || ""));
    var fee = Math.round(toNumber(paras.fee, 0));

    var payload = [
        0xA5,
        0x82,
        clamp(toInt(paras.total_spaces, 30), 0, 255),
        clamp(toInt(paras.free_count, 0), 0, 255),
        clamp(toInt(paras.occupied_count, 0), 0, 255)
    ];
    payload = payload.concat(bufferU16(clamp(fee, 0, 65535)));
    payload = payload.concat(bufferU8(lastEvent.length), lastEvent);
    payload = payload.concat(bufferU8(recognitionMode.length), recognitionMode);
    payload = payload.concat(bufferU8(lastSpace.length), lastSpace);
    payload = payload.concat(bufferU8(plate.length), plate);
    payload = payload.concat(bufferU8(billStatus.length), billStatus);
    payload = payload.concat(bufferU8(serverTime.length), serverTime);
    return payload;
}

function normalizePayload(payload) {
    if (typeof payload === "string") {
        return hexToBytes(payload);
    }
    var bytes = [];
    for (var i = 0; i < payload.length; i++) {
        bytes.push(payload[i] & 0xFF);
    }
    return bytes;
}

function hexToBytes(hex) {
    var clean = hex.replace(/\s+/g, "");
    var bytes = [];
    for (var i = 0; i < clean.length; i += 2) {
        bytes.push(parseInt(clean.substr(i, 2), 16));
    }
    return bytes;
}

function readU8(bytes, offset) {
    ensureLength(bytes, offset + 1);
    return bytes[offset] & 0xFF;
}

function readU16(bytes, offset) {
    ensureLength(bytes, offset + 2);
    return ((bytes[offset] & 0xFF) << 8) | (bytes[offset + 1] & 0xFF);
}

function readVarString(bytes, offset) {
    var len = readU8(bytes, offset);
    offset += 1;
    ensureLength(bytes, offset + len);
    var chars = [];
    for (var i = 0; i < len; i++) {
        chars.push(String.fromCharCode(bytes[offset + i]));
    }
    return { value: chars.join(""), offset: offset + len };
}

function ensureLength(bytes, minLength) {
    if (bytes.length < minLength) {
        throw new Error("payload too short");
    }
}

function bufferU8(value) {
    return [value & 0xFF];
}

function bufferU16(value) {
    return [(value >> 8) & 0xFF, value & 0xFF];
}

function asciiBytes(text) {
    var result = [];
    for (var i = 0; i < text.length; i++) {
        var code = text.charCodeAt(i);
        result.push(code > 127 ? 0x3F : code);
    }
    return result;
}

function commandNameFromCode(code) {
    if (code === 0x82) return "SYNC_PARKING_STATE";
    return "SHOW_MESSAGE";
}

function csqToRssi(csq) {
    if (csq === 99) return -120;
    return -113 + (csq * 2);
}

function toInt(value, defaultValue) {
    var number = parseInt(value, 10);
    return isNaN(number) ? defaultValue : number;
}

function toNumber(value, defaultValue) {
    var number = Number(value);
    return isNaN(number) ? defaultValue : number;
}

function clamp(value, min, max) {
    if (value < min) return min;
    if (value > max) return max;
    return value;
}

function requestIdFromTopic(topic) {
    if (!topic) return "";
    var match = String(topic).match(/request_id=([^&]+)/);
    return match ? match[1] : "";
}

function errorReport(code, message) {
    return {
        msg_type: "properties_report",
        services: [
            {
                service_id: "NetworkService",
                properties: {
                    network_status: "error",
                    heartbeat: 0,
                    error_code: code,
                    error_message: message
                }
            }
        ]
    };
}
