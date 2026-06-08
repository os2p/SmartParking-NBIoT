#ifndef __OLED_H__
#define __OLED_H__

#ifdef __cplusplus
extern "C" {
#endif

#include "main.h"
#include "i2c.h"

#define OLED_WIDTH 128
#define OLED_HEIGHT 64

void OLED_Init(void);
void OLED_Clear(void);
void OLED_Update(void);
void OLED_SetCursor(uint8_t x, uint8_t page);
void OLED_Puts(const char *text);
void OLED_PrintLine(uint8_t page, const char *text);
void OLED_ShowHome(uint8_t free_count, uint8_t occupied_count, const char *mode, const char *plate);
void OLED_ShowMessage(const char *line1, const char *line2, uint8_t ttl_seconds);

#ifdef __cplusplus
}
#endif

#endif
