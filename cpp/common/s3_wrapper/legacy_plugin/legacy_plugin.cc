/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

extern "C"
{
int obj_open_backend(void **) { return 0; }
int obj_close_backend(void *) { return 0; }
int obj_create_client(void *, const void *, void **) { return 0; }
int obj_remove_client(void *) { return 0; }
int obj_cancel_all_reads() { return 0; }
int obj_remove_all_clients() { return 0; }
}
