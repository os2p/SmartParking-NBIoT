/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "i2c.h"
#include "usart.h"
#include "gpio.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include "bc28_parser.h"
#include "oled.h"

#include <stdio.h>
#include <string.h>

/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */
#define DEMO_OLED_FIXED 0
#define BC28_PROPERTY_MSG_ID 0x01U
#define BC28_DEFAULT_CSQ 24U
#define BC28_HEARTBEAT_INTERVAL_MS 30000U
#define BC28_FIRST_HEARTBEAT_DELAY_MS 5000U
#define BC28_CSQ_QUERY_INTERVAL_MS 10000U
#define BC28_CSQ_SETTLE_MS 300U
#define BC28_AT_TIMEOUT_MS 500U
#define PROPERTY_PAYLOAD_MAX 128U

/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/

/* USER CODE BEGIN PV */
static uint8_t bc28_rx_byte;
static uint8_t parking_total_spaces = 30;
static uint8_t parking_free_count = 30;
static uint8_t parking_occupied_count = 0;
static uint16_t parking_fee = 0;
static uint8_t parking_csq = BC28_DEFAULT_CSQ;
static char parking_event[12] = "entry";
static char parking_recognition_mode[12] = "entry";
static char parking_mode[12] = "ENTRY";
static char parking_space[8] = "V00";
static char parking_plate[20] = "--";
static char parking_bill_status[12] = "free";
static char parking_server_time[24] = "2026-05-26 00:00:00";
static uint32_t message_until_tick = 0;
static uint32_t next_heartbeat_tick = 0;
static uint32_t next_csq_query_tick = 0;
static uint32_t pending_property_report_tick = 0;
static uint8_t showing_message = 0;
static uint8_t property_report_pending = 0;

/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
/* USER CODE BEGIN PFP */
static void Debug_Print(const char *text);
static void BC28_SendText(const char *text);
static void BC28_SendInitCommands(void);
static void BC28_QueryCsq(void);
static void BC28_SchedulePropertyReport(uint32_t delay_ms);
static void BC28_SendCommandAck(uint8_t rsp_id, uint16_t mid);
static void BC28_ReportProperties(void);
static void App_HandleMessage(const BC28_Message *msg);
static void App_ShowHome(void);
static void App_ShowDemoPage(uint8_t page);
static void App_UpdateDemoDisplay(void);

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */
static void Debug_Print(const char *text)
{
  HAL_UART_Transmit(&huart2, (uint8_t *)text, (uint16_t)strlen(text), 100);
}

static void BC28_SendText(const char *text)
{
  HAL_UART_Transmit(&huart1, (uint8_t *)text, (uint16_t)strlen(text), BC28_AT_TIMEOUT_MS);
}

static void BC28_SendInitCommands(void)
{
  BC28_SendText("AT+NNMI=1\r\n");
  HAL_Delay(150);
  BC28_SendText("AT+CSCON=1\r\n");
  HAL_Delay(150);
  BC28_SendText("AT+NPSMR=1\r\n");
  HAL_Delay(150);
  BC28_SendText("AT+CPSMS=0\r\n");
  HAL_Delay(150);
  BC28_SendText("AT+CEDRXS=0\r\n");
  HAL_Delay(150);
}

static void BC28_QueryCsq(void)
{
  BC28_SendText("AT+CSQ\r\n");
}

static void BC28_SchedulePropertyReport(uint32_t delay_ms)
{
  BC28_QueryCsq();
  pending_property_report_tick = HAL_GetTick() + delay_ms;
  property_report_pending = 1;
}

static void BytesToHex(const uint8_t *bytes, uint16_t len, char *hex)
{
  static const char table[] = "0123456789ABCDEF";
  uint16_t i;
  for (i = 0; i < len; i++)
  {
    hex[i * 2U] = table[(bytes[i] >> 4) & 0x0F];
    hex[i * 2U + 1U] = table[bytes[i] & 0x0F];
  }
  hex[len * 2U] = '\0';
}

static uint16_t PayloadAppendString(uint8_t *payload, uint16_t idx, uint16_t max_len, const char *text)
{
  uint16_t len = (uint16_t)strlen(text);
  if (len > 255U)
  {
    len = 255U;
  }
  if (idx >= max_len)
  {
    return idx;
  }
  if (idx + 1U + len > max_len)
  {
    len = max_len - idx - 1U;
  }
  payload[idx++] = (uint8_t)len;
  if (len > 0U)
  {
    memcpy(&payload[idx], text, len);
    idx += len;
  }
  return idx;
}

static void BC28_SendNmgs(const uint8_t *payload, uint16_t payload_len)
{
  static char hex[PROPERTY_PAYLOAD_MAX * 2U + 1U];
  static char cmd[PROPERTY_PAYLOAD_MAX * 2U + 32U];

  BytesToHex(payload, payload_len, hex);
  snprintf(cmd, sizeof(cmd), "AT+NMGS=%u,%s\r\n", payload_len, hex);
  BC28_SendText(cmd);
}

static void BC28_SendCommandAck(uint8_t rsp_id, uint16_t mid)
{
  uint8_t payload[4];
  payload[0] = rsp_id;
  payload[1] = (uint8_t)((mid >> 8) & 0xFF);
  payload[2] = (uint8_t)(mid & 0xFF);
  payload[3] = 0x00;
  BC28_SendNmgs(payload, sizeof(payload));
}

static void BC28_ReportProperties(void)
{
  uint8_t payload[PROPERTY_PAYLOAD_MAX];
  uint16_t idx = 0;
  char log[40];

  payload[idx++] = BC28_PROPERTY_MSG_ID;
  payload[idx++] = parking_total_spaces;
  payload[idx++] = parking_free_count;
  payload[idx++] = parking_occupied_count;
  payload[idx++] = (uint8_t)((parking_fee >> 8) & 0xFF);
  payload[idx++] = (uint8_t)(parking_fee & 0xFF);
  payload[idx++] = parking_csq;
  idx = PayloadAppendString(payload, idx, sizeof(payload), parking_event);
  idx = PayloadAppendString(payload, idx, sizeof(payload), parking_recognition_mode);
  idx = PayloadAppendString(payload, idx, sizeof(payload), parking_space);
  idx = PayloadAppendString(payload, idx, sizeof(payload), parking_plate);
  idx = PayloadAppendString(payload, idx, sizeof(payload), parking_bill_status);
  idx = PayloadAppendString(payload, idx, sizeof(payload), parking_server_time);

  BC28_SendNmgs(payload, idx);
  snprintf(log, sizeof(log), "REPORT len=%u\r\n", idx);
  Debug_Print(log);
}

static void App_ShowHome(void)
{
  OLED_ShowHome(parking_free_count, parking_occupied_count, parking_mode, parking_plate);
  showing_message = 0;
}

static void App_ShowDemoPage(uint8_t page)
{
  const char *plate = "\xE9\x84\x82" "A9Q81H";

  OLED_Clear();
  (void)page;
  OLED_PrintLine(1, "\xE4\xB8\x80\xE8\xB7\xAF\xE9\xA1\xBA\xE9\xA3\x8E");
  OLED_PrintLine(3, plate);
  OLED_Update();
}

static void App_UpdateDemoDisplay(void)
{
  App_ShowDemoPage(0);
  HAL_Delay(1000);
}

static void App_HandleMessage(const BC28_Message *msg)
{
  char log[96];

  if (msg->type == BC28_MSG_SHOW_MESSAGE)
  {
    OLED_ShowMessage(msg->line1, msg->line2, msg->ttl_seconds);
    message_until_tick = HAL_GetTick() + (uint32_t)(msg->ttl_seconds ? msg->ttl_seconds : 5) * 1000U;
    showing_message = 1;
    BC28_SendCommandAck(0x91U, msg->mid);
    snprintf(log, sizeof(log), "SHOW mid=%u %s %s\r\n", msg->mid, msg->line1, msg->line2);
    Debug_Print(log);
  }
  else if (msg->type == BC28_MSG_CSQ)
  {
    char log[32];
    if (msg->csq != 99U)
    {
      parking_csq = msg->csq;
    }
    snprintf(log, sizeof(log), "CSQ=%u\r\n", parking_csq);
    Debug_Print(log);
  }
  else if (msg->type == BC28_MSG_SYNC_STATE)
  {
    parking_total_spaces = msg->total_spaces;
    parking_free_count = msg->free_count;
    parking_occupied_count = msg->occupied_count;
    parking_fee = msg->fee;
    if (msg->last_event[0])
    {
      strncpy(parking_event, msg->last_event, sizeof(parking_event) - 1);
      parking_event[sizeof(parking_event) - 1] = '\0';
    }
    if (msg->recognition_mode[0])
    {
      strncpy(parking_recognition_mode, msg->recognition_mode, sizeof(parking_recognition_mode) - 1);
      parking_recognition_mode[sizeof(parking_recognition_mode) - 1] = '\0';
      if (strcmp(msg->recognition_mode, "entry") == 0)
      {
        strncpy(parking_mode, "ENTRY", sizeof(parking_mode) - 1);
      }
      else if (strcmp(msg->recognition_mode, "exit") == 0)
      {
        strncpy(parking_mode, "EXIT", sizeof(parking_mode) - 1);
      }
      else
      {
        strncpy(parking_mode, msg->recognition_mode, sizeof(parking_mode) - 1);
      }
      parking_mode[sizeof(parking_mode) - 1] = '\0';
    }
    if (msg->last_space[0])
    {
      strncpy(parking_space, msg->last_space, sizeof(parking_space) - 1);
      parking_space[sizeof(parking_space) - 1] = '\0';
    }
    if (msg->last_plate[0])
    {
      strncpy(parking_plate, msg->last_plate, sizeof(parking_plate) - 1);
      parking_plate[sizeof(parking_plate) - 1] = '\0';
    }
    if (msg->bill_status[0])
    {
      strncpy(parking_bill_status, msg->bill_status, sizeof(parking_bill_status) - 1);
      parking_bill_status[sizeof(parking_bill_status) - 1] = '\0';
    }
    if (msg->server_time[0])
    {
      strncpy(parking_server_time, msg->server_time, sizeof(parking_server_time) - 1);
      parking_server_time[sizeof(parking_server_time) - 1] = '\0';
    }
    if (!showing_message)
    {
      App_ShowHome();
    }
    BC28_SendCommandAck(0x92U, msg->mid);
    BC28_SchedulePropertyReport(BC28_CSQ_SETTLE_MS);
    next_heartbeat_tick = HAL_GetTick() + BC28_HEARTBEAT_INTERVAL_MS;
    snprintf(log, sizeof(log), "SYNC mid=%u free=%u occ=%u plate=%s\r\n",
             msg->mid, msg->free_count, msg->occupied_count, msg->last_plate);
    Debug_Print(log);
  }
  else
  {
    Debug_Print("UNKNOWN BC28 MSG\r\n");
  }
}

void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
  if (huart->Instance == USART1)
  {
    BC28_ParserInputByte(bc28_rx_byte);
    HAL_UART_Receive_IT(&huart1, &bc28_rx_byte, 1);
  }
}

/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_I2C1_Init();
  MX_USART1_UART_Init();
  MX_USART2_UART_Init();
  /* USER CODE BEGIN 2 */
  BC28_ParserInit();
  OLED_Init();
#if DEMO_OLED_FIXED
  App_ShowDemoPage(0);
  Debug_Print("\r\nSmartParking STM32 demo display start\r\n");
#else
  App_ShowHome();
  Debug_Print("\r\nSmartParking STM32 start\r\n");
#endif
  HAL_UART_Receive_IT(&huart1, &bc28_rx_byte, 1);
  BC28_SendInitCommands();
  BC28_QueryCsq();
  next_heartbeat_tick = HAL_GetTick() + BC28_FIRST_HEARTBEAT_DELAY_MS;
  next_csq_query_tick = HAL_GetTick() + BC28_CSQ_QUERY_INTERVAL_MS;

  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1)
  {
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
#if DEMO_OLED_FIXED
    App_UpdateDemoDisplay();
#else
    BC28_Message msg;
    if (BC28_ParserPopMessage(&msg))
    {
      App_HandleMessage(&msg);
    }

    if (showing_message && HAL_GetTick() >= message_until_tick)
    {
      App_ShowHome();
    }

    if (property_report_pending && (int32_t)(HAL_GetTick() - pending_property_report_tick) >= 0)
    {
      BC28_ReportProperties();
      property_report_pending = 0;
    }

    if ((int32_t)(HAL_GetTick() - next_heartbeat_tick) >= 0)
    {
      BC28_SchedulePropertyReport(BC28_CSQ_SETTLE_MS);
      next_heartbeat_tick = HAL_GetTick() + BC28_HEARTBEAT_INTERVAL_MS;
    }

    if ((int32_t)(HAL_GetTick() - next_csq_query_tick) >= 0)
    {
      BC28_QueryCsq();
      next_csq_query_tick = HAL_GetTick() + BC28_CSQ_QUERY_INTERVAL_MS;
    }
#endif

    HAL_Delay(20);
  }
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
  RCC_OscInitStruct.HSEState = RCC_HSE_ON;
  RCC_OscInitStruct.HSEPredivValue = RCC_HSE_PREDIV_DIV1;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
  RCC_OscInitStruct.PLL.PLLMUL = RCC_PLL_MUL9;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_2) != HAL_OK)
  {
    Error_Handler();
  }
}

/* USER CODE BEGIN 4 */

/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN E rror_Handler_Debug */
  /* User can add his own implementation to report the HAL error return state */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
