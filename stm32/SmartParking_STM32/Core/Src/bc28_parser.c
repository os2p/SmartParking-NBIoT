#include "bc28_parser.h"

#include <ctype.h>
#include <stddef.h>
#include <string.h>

#define LINE_BUF_SIZE 192
#define PAYLOAD_SIZE 96

static char line_buf[LINE_BUF_SIZE];
static uint16_t line_len;
static volatile uint8_t message_ready;
static BC28_Message pending_message;

static int HexValue(char c)
{
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return -1;
}

static uint16_t HexToBytes(const char *hex, uint8_t *out, uint16_t max_len)
{
  uint16_t len = 0;
  while (hex[0] && hex[1] && len < max_len)
  {
    int hi = HexValue(hex[0]);
    int lo = HexValue(hex[1]);
    if (hi < 0 || lo < 0)
    {
      break;
    }
    out[len++] = (uint8_t)((hi << 4) | lo);
    hex += 2;
  }
  return len;
}

static void CopyAsciiField(char *dst, uint8_t dst_len, const uint8_t *src, uint8_t src_len)
{
  uint8_t n = 0;
  if (dst_len == 0)
  {
    return;
  }
  while (n < src_len && n < dst_len - 1 && src[n] != 0)
  {
    uint8_t ch = src[n];
    dst[n] = (ch >= 32 && ch <= 126) ? (char)ch : '?';
    n++;
  }
  dst[n] = '\0';
}

static uint8_t CopyZeroString(char *dst, uint8_t dst_len, const uint8_t *src, uint16_t len, uint16_t *idx)
{
  uint8_t n = 0;
  if (dst_len == 0)
  {
    return 0;
  }
  while (*idx < len && src[*idx] != 0)
  {
    if (n < dst_len - 1)
    {
      uint8_t ch = src[*idx];
      dst[n++] = (ch >= 32 && ch <= 126) ? (char)ch : '?';
    }
    (*idx)++;
  }
  if (*idx < len && src[*idx] == 0)
  {
    (*idx)++;
  }
  dst[n] = '\0';
  return n;
}

static void CopyPlateText(char *dst, uint8_t dst_len, const uint8_t *src, uint16_t len)
{
  uint8_t n = 0;
  uint16_t i = 0;
  if (dst_len == 0)
  {
    return;
  }

  while (i < len && src[i] != 0 && n < dst_len - 1)
  {
    if (i + 2 < len &&
        (src[i] & 0xF0) == 0xE0 &&
        (src[i + 1] & 0xC0) == 0x80 &&
        (src[i + 2] & 0xC0) == 0x80)
    {
      if (n < dst_len - 3)
      {
        dst[n++] = (char)src[i];
        dst[n++] = (char)src[i + 1];
        dst[n++] = (char)src[i + 2];
      }
      i += 3;
      continue;
    }
    if (src[i] >= 32 && src[i] <= 126)
    {
      dst[n++] = (char)src[i];
    }
    i++;
  }
  dst[n] = '\0';
}

static uint16_t ReadMid(const uint8_t *payload, uint16_t len)
{
  if (len > 2)
  {
    return ((uint16_t)payload[1] << 8) | payload[2];
  }
  return 0;
}

static uint8_t BytesMatch(const uint8_t *src, uint16_t len, uint16_t idx, const char *text)
{
  uint16_t text_len = (uint16_t)strlen(text);
  if (idx + text_len > len)
  {
    return 0;
  }
  return (memcmp(&src[idx], text, text_len) == 0);
}

static uint8_t CopyEventToken(char *dst, uint8_t dst_len, const uint8_t *payload, uint16_t len, uint16_t *idx)
{
  if (BytesMatch(payload, len, *idx, "entry"))
  {
    CopyAsciiField(dst, dst_len, &payload[*idx], 5);
    *idx += 5;
    return 1;
  }
  if (BytesMatch(payload, len, *idx, "exit"))
  {
    CopyAsciiField(dst, dst_len, &payload[*idx], 4);
    *idx += 4;
    return 1;
  }
  if (dst_len > 0)
  {
    dst[0] = '\0';
  }
  return 0;
}

static uint16_t FindAsciiToken(const uint8_t *payload, uint16_t start, uint16_t len, const char *token)
{
  uint16_t token_len = (uint16_t)strlen(token);
  uint16_t i;
  if (token_len == 0 || len < token_len)
  {
    return len;
  }
  for (i = start; i + token_len <= len; i++)
  {
    if (memcmp(&payload[i], token, token_len) == 0)
    {
      return i;
    }
  }
  return len;
}

static uint8_t ParseUint8(const char *text, uint8_t *value)
{
  uint16_t result = 0;
  uint8_t seen_digit = 0;
  while (*text >= '0' && *text <= '9')
  {
    seen_digit = 1;
    result = (uint16_t)(result * 10U + (uint8_t)(*text - '0'));
    if (result > 255U)
    {
      result = 255U;
    }
    text++;
  }
  if (!seen_digit)
  {
    return 0;
  }
  *value = (uint8_t)result;
  return 1;
}

static uint8_t ParseCsqLine(const char *line, BC28_Message *msg)
{
  const char *tag = strstr(line, "+CSQ:");
  const char *p;
  if (tag == NULL)
  {
    return 0;
  }

  p = tag + 5;
  while (*p == ' ')
  {
    p++;
  }

  memset(msg, 0, sizeof(*msg));
  msg->type = BC28_MSG_CSQ;
  return ParseUint8(p, &msg->csq);
}

static void ParseShowMessage(const uint8_t *payload, uint16_t len, BC28_Message *msg)
{
  msg->type = BC28_MSG_SHOW_MESSAGE;
  msg->mid = ReadMid(payload, len);

  if (len >= 11)
  {
    CopyAsciiField(msg->message_type, sizeof(msg->message_type), &payload[3], 7);
    msg->ttl_seconds = payload[10];
  }
  if (len >= 18)
  {
    CopyAsciiField(msg->line1, sizeof(msg->line1), &payload[11], 7);
  }
  if (len > 18)
  {
    CopyPlateText(msg->line2, sizeof(msg->line2), &payload[18], len - 18);
  }
}

static void ParseSyncState(const uint8_t *payload, uint16_t len, BC28_Message *msg)
{
  uint16_t idx;
  uint16_t bill_idx;
  uint16_t paid_idx;

  msg->type = BC28_MSG_SYNC_STATE;
  msg->mid = ReadMid(payload, len);

  if (len >= 7)
  {
    msg->total_spaces = payload[3];
    msg->free_count = payload[4];
    msg->occupied_count = payload[5];
    msg->fee = payload[6];
  }

  idx = 7;
  if (CopyEventToken(msg->last_event, sizeof(msg->last_event), payload, len, &idx) &&
      CopyEventToken(msg->recognition_mode, sizeof(msg->recognition_mode), payload, len, &idx))
  {
    if (idx + 3 <= len)
    {
      CopyAsciiField(msg->last_space, sizeof(msg->last_space), &payload[idx], 3);
      idx += 3;
    }

    bill_idx = FindAsciiToken(payload, idx, len, "free");
    paid_idx = FindAsciiToken(payload, idx, len, "paid");
    if (paid_idx < bill_idx)
    {
      bill_idx = paid_idx;
    }

    if (bill_idx < len)
    {
      CopyPlateText(msg->last_plate, sizeof(msg->last_plate), &payload[idx], bill_idx - idx);
      CopyAsciiField(msg->bill_status, sizeof(msg->bill_status), &payload[bill_idx], 4);
      idx = bill_idx + 4;
      if (idx < len)
      {
        CopyAsciiField(msg->server_time, sizeof(msg->server_time), &payload[idx], (uint8_t)(len - idx));
      }
      return;
    }
  }

  if (len >= 8)
  {
    msg->fee = ((uint16_t)payload[6] << 8) | payload[7];
  }

  idx = 8;
  CopyZeroString(msg->last_event, sizeof(msg->last_event), payload, len, &idx);
  CopyZeroString(msg->recognition_mode, sizeof(msg->recognition_mode), payload, len, &idx);
  CopyZeroString(msg->last_space, sizeof(msg->last_space), payload, len, &idx);

  uint16_t plate_start = idx;
  while (idx < len && payload[idx] != 0)
  {
    idx++;
  }
  CopyPlateText(msg->last_plate, sizeof(msg->last_plate), &payload[plate_start], idx - plate_start);
  if (idx < len && payload[idx] == 0)
  {
    idx++;
  }

  CopyZeroString(msg->bill_status, sizeof(msg->bill_status), payload, len, &idx);
  CopyZeroString(msg->server_time, sizeof(msg->server_time), payload, len, &idx);
}

static void HandleLine(const char *line)
{
  const char *tag = strstr(line, "+NNMI:");
  BC28_Message msg;
  if (ParseCsqLine(line, &msg))
  {
    pending_message = msg;
    message_ready = 1;
    return;
  }

  if (tag == NULL)
  {
    return;
  }

  const char *comma = strchr(tag, ',');
  if (comma == NULL)
  {
    return;
  }

  uint8_t payload[PAYLOAD_SIZE];
  uint16_t payload_len = HexToBytes(comma + 1, payload, sizeof(payload));
  if (payload_len == 0)
  {
    return;
  }

  memset(&msg, 0, sizeof(msg));

  if (payload[0] == 0x81)
  {
    ParseShowMessage(payload, payload_len, &msg);
  }
  else if (payload[0] == 0x82)
  {
    ParseSyncState(payload, payload_len, &msg);
  }
  else
  {
    msg.type = BC28_MSG_UNKNOWN;
    msg.mid = ReadMid(payload, payload_len);
  }

  pending_message = msg;
  message_ready = 1;
}

void BC28_ParserInit(void)
{
  line_len = 0;
  message_ready = 0;
  memset(line_buf, 0, sizeof(line_buf));
  memset(&pending_message, 0, sizeof(pending_message));
}

void BC28_ParserInputByte(uint8_t byte)
{
  if (byte == '\r')
  {
    return;
  }

  if (byte == '\n')
  {
    if (line_len > 0)
    {
      line_buf[line_len] = '\0';
      HandleLine(line_buf);
      line_len = 0;
    }
    return;
  }

  if (line_len < LINE_BUF_SIZE - 1)
  {
    line_buf[line_len++] = (char)byte;
  }
  else
  {
    line_len = 0;
  }
}

uint8_t BC28_ParserPopMessage(BC28_Message *out)
{
  if (!message_ready || out == NULL)
  {
    return 0;
  }
  __disable_irq();
  *out = pending_message;
  message_ready = 0;
  __enable_irq();
  return 1;
}
