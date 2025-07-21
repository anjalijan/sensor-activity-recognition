#include "Arduino_BMI270_BMM150.h"
#include <ArduinoBLE.h>
#include <stdint.h>
#include <string.h>

#define SENSOR_AXES 3

union raw_sensor_data {
  struct __attribute__( ( packed ) ) {
    float accel_values[SENSOR_AXES];
    float gyro_values[SENSOR_AXES];
    float mag_values[SENSOR_AXES];
    uint32_t timestamp;
    uint32_t sequence;
  };
  uint8_t bytes[ 3 * SENSOR_AXES * sizeof( float ) + 2 * sizeof( unsigned long ) ];
};

typedef struct __attribute__((packed)) {
  uint8_t address[6];
  int8_t rssi;
  uint32_t timestamp;
  char name[32];
  uint32_t sequence;
} BLEDataPacket;

const uint8_t IMU_DATA_TYPE = 0x01;
const uint8_t BLE_DATA_TYPE = 0x02;

const char* TARGET_NAMES[] = {
  "Galaxy A53 5G",
  "Anjali's S21 FE",
  "Rohi",
  "V2321"
};
const size_t NUM_TARGET_NAMES = sizeof(TARGET_NAMES) / sizeof(TARGET_NAMES[0]);

union raw_sensor_data rawSensorData;
uint32_t sequenceCounter = 0;
uint32_t bleSequenceCounter = 0;

void setup() {
  Serial.begin(115200);
  while (!Serial);
  if (!IMU.begin()) {
    Serial.println("Failed to initialize IMU!");
    while (1);
  }
  if (!BLE.begin()) {
    Serial.println("starting Bluetooth® Low Energy module failed!");
    while (1);
  }
  Serial.println("IMU and BLE initialized - Binary Output Mode");
  BLE.scan();
}

void sendIMUData() {
  float ax, ay, az, gx, gy, gz, mx, my, mz;
  bool new_acc_data = IMU.accelerationAvailable();
  bool new_gyro_data = IMU.gyroscopeAvailable();
  bool new_mag_data = IMU.magneticFieldAvailable();

  // Update sensor arrays only if new data is available
  if (new_acc_data) {
    IMU.readAcceleration(ax, ay, az);
    rawSensorData.accel_values[0] = ax;
    rawSensorData.accel_values[1] = ay;
    rawSensorData.accel_values[2] = az;
  }
  if (new_gyro_data) {
    IMU.readGyroscope(gx, gy, gz);
    rawSensorData.gyro_values[0] = gx;
    rawSensorData.gyro_values[1] = gy;
    rawSensorData.gyro_values[2] = gz;
  }
  if (new_mag_data) {
    IMU.readMagneticField(mx, my, mz);
    rawSensorData.mag_values[0] = mx;
    rawSensorData.mag_values[1] = my;
    rawSensorData.mag_values[2] = mz;
  }

  // If any sensor has new data, send the packet
  if (new_acc_data || new_gyro_data || new_mag_data) {
    rawSensorData.timestamp = millis();
    rawSensorData.sequence = sequenceCounter++;
    Serial.write(IMU_DATA_TYPE);
    Serial.write(rawSensorData.bytes, sizeof rawSensorData.bytes);
  }
}

void sendBLEData(BLEDevice peripheral) {
  BLEDataPacket dataPacket;
  sscanf(peripheral.address().c_str(), "%hhx:%hhx:%hhx:%hhx:%hhx:%hhx",
         &dataPacket.address[0], &dataPacket.address[1], &dataPacket.address[2],
         &dataPacket.address[3], &dataPacket.address[4], &dataPacket.address[5]);
  dataPacket.rssi = (int8_t)peripheral.rssi();
  dataPacket.timestamp = millis();
  String localName = peripheral.localName();
  if (localName.length() == 0) localName = "<unknown>";
  strncpy(dataPacket.name, localName.c_str(), sizeof(dataPacket.name) - 1);
  dataPacket.name[sizeof(dataPacket.name) - 1] = '\0';
  dataPacket.sequence = (uint32_t)bleSequenceCounter++;
  Serial.write(BLE_DATA_TYPE);
  Serial.write((uint8_t*)&dataPacket, sizeof(BLEDataPacket));
}

bool isTargetDevice(BLEDevice peripheral) {
  String localName = peripheral.localName();
  for (size_t i = 0; i < NUM_TARGET_NAMES; i++) {
    if (localName.equalsIgnoreCase(TARGET_NAMES[i])) return true;
  }
  return false;
}

void scanAndSendBLE() {
  BLEDevice peripheral = BLE.available();
  if (peripheral && isTargetDevice(peripheral)) sendBLEData(peripheral);
}

void loop() {
  sendIMUData();
  scanAndSendBLE();
  delay(1);
}