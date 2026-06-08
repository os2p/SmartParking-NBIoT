#ifndef __BC28_PARSER_H__
#define __BC28_PARSER_H__

#ifdef __cplusplus
extern "C" {
#endif

#include "main.h"

typedef enum
{
  BC28_MSG_NONE = 0,
  BC28_MSG_SHOW_MESSAGE,
  BC28_MSG_SYNC_STATE,
  BC28_MSG_CSQ,
  BC28_MSG_UNKNOWN
} BC28_MessageType;

typedef struct
{
  BC28_MessageType type;
  uint16_t mid;
  uint8_t total_spaces;
  uint8_t free_count;
  uint8_t occupied_count;
  uint16_t fee;
  uint8_t csq;
  uint8_t ttl_seconds;
  char last_event[12];
  char recognition_mode[12];
  char last_space[8];
  char last_plate[20];
  char bill_status[12];
  char server_time[24];
  char message_type[12];
  char line1[16];
  char line2[20];
} BC28_Message;

void BC28_ParserInit(void);
void BC28_ParserInputByte(uint8_t byte);
uint8_t BC28_ParserPopMessage(BC28_Message *out);

#ifdef __cplusplus
}
#endif

#endif
