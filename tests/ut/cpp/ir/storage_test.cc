/**
 * Copyright 2025 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "gtest/gtest.h"
#include "ir/tensor/storage.h"
#include "common/common.h"
 
namespace mrt {
namespace ir {

class StorageTest : public testing::Test {
protected:
    void SetUp() override {
        data_size = 1024;
        data = malloc(data_size);
    }

    void TearDown() override {
        if (data != nullptr) {
            free(data);
            data = nullptr;
        }
    }

    void* data;
    size_t data_size;
    hardware::Device device{hardware::DeviceType::CPU};
};

TEST_F(StorageTest, TestConstructor) {
    Storage storage(data_size, device);
    EXPECT_EQ(storage.SizeBytes(), data_size);
    EXPECT_EQ(storage.GetDevice().type, device.type);
    EXPECT_TRUE(storage.CheckOwnsData());
    EXPECT_EQ(storage.Data(), nullptr);
}

TEST_F(StorageTest, TestConstructorWithNonOwnedData) {
    Storage storage(data, data_size, device);
    EXPECT_EQ(storage.SizeBytes(), data_size);
    EXPECT_EQ(storage.GetDevice().type, device.type);
    EXPECT_FALSE(storage.CheckOwnsData());
    EXPECT_EQ(storage.Data(), data);
}

TEST_F(StorageTest, TestResize) {
    Storage storage(data_size, device);
    storage.Resize(2048);
    EXPECT_EQ(storage.SizeBytes(), 2048);
    EXPECT_EQ(storage.Data(), nullptr);
}

TEST_F(StorageTest, TestAllocate) {
    Storage storage(data, data_size, device);
    storage.Resize(2048);
    EXPECT_FALSE(storage.CheckOwnsData());
    EXPECT_EQ(storage.Data(), data);
    
    storage.AllocateMemory();
    EXPECT_TRUE(storage.CheckOwnsData());
    EXPECT_NE(storage.Data(), data);
    EXPECT_NE(storage.Data(), nullptr);

    storage.FreeMemory();
    EXPECT_EQ(storage.Data(), nullptr);
    EXPECT_FALSE(storage.CheckOwnsData());
}

TEST_F(StorageTest, TestDoubleAllocate) {
    Storage storage(data_size, device);
    storage.AllocateMemory();

    void *dataPtr = storage.Data();
    EXPECT_THROW(storage.AllocateMemory(), std::runtime_error);
    EXPECT_EQ(storage.Data(), dataPtr);
}

TEST_F(StorageTest, TestFreeNonOwnedData) {
    Storage storage(data, data_size, device);
    EXPECT_THROW(storage.FreeMemory(), std::runtime_error);
    EXPECT_EQ(storage.Data(), data);
}

TEST_F(StorageTest, TestRelease) {
    Storage storage(data_size, device);
    storage.AllocateMemory();

    void *dataPtr = storage.Data();
    void *releasePtr = storage.Release();
    EXPECT_EQ(dataPtr, releasePtr);
    EXPECT_EQ(storage.Data(), nullptr);
    EXPECT_FALSE(storage.CheckOwnsData());

    free(releasePtr);
}

TEST_F(StorageTest, TestDestructorWithNonOwnedData) {
    void* dataPtr = malloc(512);
    {
        Storage storage(dataPtr, 512, device);
    }
    EXPECT_NO_THROW(free(dataPtr));
}

}  // namespace ir
}  // namespace mrt
