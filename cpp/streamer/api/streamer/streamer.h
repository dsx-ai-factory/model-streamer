/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef RUNAI_FILE_STREAMER_STREAMER_H
#define RUNAI_FILE_STREAMER_STREAMER_H

// Plain C that also compiles as C++, because this header ships in the SDK tarball and a C program
// must be able to include it.

#include <stddef.h>
#include <stdint.h>

#include "streamer/device.h"
#include "streamer/response_code.h"
#include "streamer/submission_id.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*RunaiFileStreamerFileListCallback)(const char* path, size_t file_size, void* user_data);

// Library for reading files concurrently into host memory buffers
// A single submission (runai_file_streamer_request) may cover many files, and many submissions may be in flight at
// once - each response carries the id of the submission it belongs to
// NOT THREAD SAFE - caller must not send requests and responses in parallel

// Creates a streamer object; returns Success or an error code.
// Takes no configuration arguments - the streamer configures itself from the environment. Each variable
// below sets BOTH backends; when a variable is unset the two backends fall back to different defaults:
//   RUNAI_STREAMER_CONCURRENCY    : number of worker threads. Unset: 16 filesystem, 8 object storage
//   RUNAI_STREAMER_CHUNK_BYTESIZE : bytes per read call. Unset: 2 MiB filesystem, the S3 client default
//                                   for object storage. Minimums are enforced - 2 MiB and 5 MiB respectively
// Worker pools are created lazily, one per backend actually used.

int runai_file_streamer_start(void ** streamer /* return parameter */);

// destroys streamer object

void runai_file_streamer_end(void * streamer);

// Set the streamer's object-storage credentials as a general key/value dictionary (param_keys /
// param_values / num_params). Keys are the plugin's canonical config-parameter names (e.g.
// "access_key_id", "secret_access_key", "session_token", "region", "endpoint", "use_virtual_addressing"); arbitrary keys are
// carried through to the backend. Credentials are streamer-scoped and set once: setting the same
// credentials again returns Success; a different set after the first returns CredentialsAlreadySet (create
// a new streamer for a different identity). Call this before submitting object-storage reads / listing.
int runai_file_streamer_set_credentials(
    void * streamer,
    const char ** param_keys,
    const char ** param_values,
    unsigned num_params
);

// Choose how filesystem reads are served: an ORDERED PREFERENCE LIST of strategy names, best first,
// e.g. "io_uring_buffered,sync_buffered". The first the host can provide wins; the rest are rejected
// with a logged reason.
//
// Names: io_uring_direct, io_uring_buffered, libaio_direct, sync_buffered. An unknown name, a
// duplicate or an empty entry returns InvalidParameterError - a typo must not silently become a
// fallback nobody asked for. A list the host cannot serve is an error too, not a quiet fall-through
// to the synchronous reader; include sync_buffered to allow that explicitly.
//
// Streamer-scoped and SET ONCE, like runai_file_streamer_set_credentials: the same value again returns Success, a
// different value returns FsStrategyConflict. A list this host cannot serve returns
// FsStrategyUnavailable. The list is resolved on the first filesystem
// submission, and any different value after that is rejected too - by then an engine has been built
// for the resolved answer. Create a new streamer to use a different strategy.
//
// Optional. Without it the streamer reads RUNAI_STREAMER_FS_STRATEGY, which itself defaults to
// "io_uring_direct,libaio_direct,sync_buffered" - the direct readers first, falling back to the
// synchronous one on a host that cannot serve them. Object-storage reads are unaffected: the
// strategy names a filesystem engine, and a submission that reads object storage never consults it.
int runai_file_streamer_set_fs_strategy(
    void * streamer,
    const char * candidates
);

// Multi-request submit: read multiple files concurrently.
//
// A submission is a list of files; each file carries a list of RANGES to read. A range is an
// arbitrary (source offset, size) within its file with its own destination - ranges need not be
// contiguous in the file, need not be contiguous in memory, and need not be ordered.
//
// num_files     : number of files to read
// paths         : list of file paths - one entry per file, however many ranges that file has
// num_ranges    : number of ranges for each file
// range_offsets : flat array of sum(num_ranges) source offsets, each within its owning file
// range_sizes   : flat array of sum(num_ranges) range sizes in bytes
// range_dsts    : flat array of sum(num_ranges) destination pointers
// device        : where those destinations live - one device for the whole submission
//
// The three flat arrays are indexed identically and grouped by file in the order of paths: file f's
// ranges occupy [sum(num_ranges[0..f)), sum(num_ranges[0..f])).
//
// DESTINATIONS MUST NOT OVERLAP - not within this submission, and not with the destination of any
// range of another submission still in flight. Submissions run concurrently, so two ranges sharing
// bytes race whatever their outcome. Not verified; the caller owns it.
//
// DESTINATION LIFETIME - a destination must stay valid until runai_file_streamer_end() returns, NOT
// merely until its range is answered.
//
// An object-storage read is handed the destination pointer and the backend fills it asynchronously. A
// request already sent cannot be cancelled, and the client that owns it is destroyed by
// runai_file_streamer_end(); that destructor is what waits for the backend SDK. Freeing a destination
// before then can leave the backend writing into memory that is gone.
//
// REUSING A DESTINATION AFTER A FAILED RANGE depends on which failure it was:
//
//   - a storage error (FileAccessError, FileTruncatedError) came from a completion, so the backend has
//     finished with that memory. Free or reuse it at once - no other outstanding range can reach those
//     bytes, by the non-overlap rule above. This is the ordinary recoverable case;
//   - UnknownError may mean the streamer stopped waiting while the read was still outstanding. Do not
//     reuse that destination. This costs nothing in practice: UnknownError already means abort the
//     whole load (see runai_file_streamer_response);
//   - DeviceDriverError, for a device destination, may mean a copy is still landing in it. Do not free
//     or reuse it;
//   - FinishedError is teardown, which the lifetime rule above already covers.
//
// RESPONSE COUNT - a submission owes exactly sum(num_ranges) responses, one per range:
//   - a ZERO-SIZED range still gets its own response (it is completed immediately, without reaching
//     storage), so it must be counted like any other;
//   - a file with num_ranges[f] == 0 contributes no responses, and is otherwise accepted.
// Size the response loop by that sum. runai_file_streamer_response blocks indefinitely at timeout_ms = 0, so a
// caller that skips zero-sized ranges when counting waits for a response that has already been
// delivered. A submission with sum(num_ranges) == 0 owes nothing and completes immediately.
//
// DEVICE - one per submission, so every destination in it lives on the same device. A load that
// scatters across several GPUs is sent as several submissions, which run together and are drained by
// their own ids. CPU and CUDA destinations are both served; any other type returns UnsupportedDeviceType
// and commits nothing, so no responses are owed for it.
//
// Credentials are NOT passed here - set them once via runai_file_streamer_set_credentials.
//  out_submission_id : always set to this submission's id once one is assigned, and left 0 only
//                      if the call fails before that (e.g. invalid parameters). On Success it
//                      identifies the submission; use it to demux responses from
//                      runai_file_streamer_response. If the call fails after the submission was committed,
//                      its responses are still delivered and can be drained by this id.
int runai_file_streamer_request(
    void * streamer,
    RunaiFileStreamerSubmissionId * out_submission_id /* return parameter */,
    unsigned num_files,
    const char ** paths,
    unsigned * num_ranges,
    size_t * range_offsets,
    size_t * range_sizes,
    void ** range_dsts,
    RunaiFileStreamerDevice device
);

// Multi-request response. Returns the next ready range from any in-flight submission.
//  out_submission_id : set to the owning submission's id (which submission this response is for).
//  file_index, index : the file, and the index of the range within that file, as submitted.
//  submission_done   : set to 1 iff this was the submission's last response (it is now complete).
//  timeout_ms        : max time to wait for a response; 0 blocks indefinitely.
// ret is the truthful per-range code (Success or a specific error), TimedOut on timeout, or
// FinishedError on teardown.
int runai_file_streamer_response(
    void * streamer,
    RunaiFileStreamerSubmissionId * out_submission_id /* return parameter */,
    unsigned * file_index /* return parameter */,
    unsigned * index /* return parameter */,
    int * submission_done /* return parameter */,
    unsigned timeout_ms
);

const char * runai_file_streamer_response_str(int response_code);

// The block a caller must lay destinations out at for THESE paths, so reads can be served with
// O_DIRECT.
//
// NOT A GETTER. It opens a file and READS on each distinct mount, walking 512, 4096, 16384, 65536
// until one is accepted - because the requirement belongs to the mount and no kernel below 6.1 will
// report it. Cached per mount on this streamer, so a 200-shard model costs one probe.
//
// FILESYSTEM paths only - object-storage URIs are skipped, since they name no mount and never reach
// O_DIRECT. A submission cannot legally mix the two (runai_file_streamer_request rejects that with
// UnsupportedBackendMix), but this is called before any submission exists, so URIs are skipped rather
// than treated as an error.
//
// Path-aware because the answer is per mount, and a request can span several. It returns the LARGEST
// any of them requires: congruence at a power of two implies congruence at every smaller one, so one
// number satisfies them all, while each mount may still use a smaller block internally.
//
// Never use a larger block than this reports. Over-padding is not free - measured on NFS under the
// `chunks` partition policy, a 64 KiB layout against a 4 KiB mount cost 2.4x the load time.
//
//  out_block  always set. On Success it is measured. On UnknownError nothing could be probed - every
//             path missing or unreadable - and it holds the host page size so the caller can still
//             lay out its buffers. Ask again on the next submission rather than caching that value:
//             a long-lived streamer would otherwise keep it for the life of the process.
//
// ret is Success, or UnknownError when nothing could be measured. It does not fail a submission.
int runai_file_streamer_probe_direct_block_size(
    void *        streamer,
    const char ** paths,
    unsigned      num_paths,
    size_t *      out_block
);

// How many asynchronous readers this process builds for `paths`.
//
// The setting is node wide and divided between the processes on the node, so a caller cannot work
// this out from the environment without repeating that rule. A ring sized from it matches the
// readers that fill it.
//
// Path-aware because the queue depth is resolved per file system type and the reader count follows
// from it: a mount whose type carries its own depth builds a different number. It returns the TOTAL
// over the mounts these paths span, since each builds its own readers and they all fill one ring.
// Object-storage URIs name no mount and are ignored.
//
// It reports 1 where these files are served by the synchronous reader and no reader is built per
// mount at all - RUNAI_STREAMER_FS_STRATEGY=sync_buffered, a memory-backed mount, or a mount whose
// engine died. Where no path names a readable mount, including when none is given, the default
// queue depth answers.
//
//  out_readers  always set, and never 0; 1 on every error exit.
//
// ret is Success, or InvalidParameterError for a null streamer, null paths with num_paths above
// zero, or a null out_readers.
int runai_file_streamer_fs_readers_per_mount(
    void *        streamer,
    const char ** paths,
    unsigned      num_paths,
    unsigned *    out_readers
);

// List files at the given object storage prefix or local directory.
//
// streamer is a handle from runai_file_streamer_start; listing reuses its object-storage clients, backend handle and
// credentials (set once via runai_file_streamer_set_credentials) rather than creating throwaway ones.
//
// A prefix that is not an object storage URI is a local directory. Only regular files are reported. A path that
// does not exist, is not a directory, or contains a directory that cannot be read (recursive listing) returns
// FileAccessError, and no callback is invoked.
//
// For each matching entry the callback is invoked as:
//   callback(path, file_size, user_data)
// where path is the full object URI or local path and file_size is the size in bytes. Entries come in no
// particular order.
// user_data is passed through to every callback invocation unchanged.
//
// Example (C99; printf needs <stdio.h>):
//   static void on_file(const char * path, size_t file_size, void * user_data)
//   {
//       unsigned * count = (unsigned *)user_data;
//       *count += 1;
//       printf("%s (%zu bytes)\n", path, file_size);
//   }
//
//   unsigned count = 0;
//   runai_file_streamer_list_files(streamer, "s3://my-bucket/models/", 1,
//                                  NULL, 0, NULL, 0, on_file, &count);
//
// allow_patterns / ignore_patterns are fnmatch(3) patterns; NULL means no filter.
int runai_file_streamer_list_files(
    void *                   streamer,
    const char *             prefix,
    int                      is_recursive,
    const char **            allow_patterns,
    unsigned                 num_allow_patterns,
    const char **            ignore_patterns,
    unsigned                 num_ignore_patterns,
    RunaiFileStreamerFileListCallback    callback,
    void *                   user_data
);

// Writing an object to object storage from memory: open, hand over ranges, close.
//
// Refused with WriteDisabled unless RUNAI_STREAMER_WRITE_ENABLED was set when the streamer was created.
// None of the three calls waits for the store. Results arrive through runai_file_streamer_response, like
// the results of reads, and like reads these calls must not run in parallel on one streamer.
//
// An object becomes visible in the store only through a successful commit. Until then nothing is visible,
// and an older object under the same path is untouched.

// Opens dst_path for writing and returns a handle for it. Does not contact the store: a missing bucket or
// denied access is reported by a later response.
//
// dst_path    : an object storage URI whose plugin supports writing (S3). InvalidParameterError otherwise.
// total_size  : the final size of the object in bytes, or 0 when it is not known. Give it when it is
//               known: without it a commit cannot be checked for missing bytes, and an object that
//               needs more than 10,000 parts of RUNAI_STREAMER_S3_WRITE_PART_SIZE fails late.
// out_handle  : names the object in runai_file_streamer_write_request and runai_file_streamer_write_close.
//
// At most RUNAI_STREAMER_OBJ_WRITE_CONCURRENCY (default 8) objects are open at once on one streamer;
// beyond that the call returns WriteLimitReached and opens nothing. An object is open from this call
// until the RESPONSE to its close is returned by runai_file_streamer_response.
int runai_file_streamer_write_open(
    void * streamer,
    const char * dst_path,
    size_t total_size,
    uint64_t * out_handle /* return parameter */
);

// Hands over ranges to write: range_sizes[i] bytes at src_ptrs[i] go to offset dst_offsets[i] of their
// object. The arrays are laid out as in runai_file_streamer_request: flat, grouped by object in the order
// of dst_handles, num_ranges[f] consecutive entries for object f.
//
// ORDER - the ranges of an object must continue it where the previous range ended, starting at offset 0,
// each byte once. A range out of order is accepted by this call and answered with InvalidParameterError;
// the object then fails and nothing is published.
//
// SOURCE LIFETIME - a range's memory must stay valid and unchanged until its response.
//
// RESPONSE COUNT - one response per range. For a range, file_index is the position of its object in
// dst_handles and index is its position among that object's ranges. Success means the bytes were copied
// out of the caller's memory, NOT that they are stored. An error on a range that has bytes means the object
// will not be published.
//
// A range of no bytes is answered like any other, and its source may be null. It adds nothing to the
// object, so an error on it need not fail the object: the response to the commit tells.
//
// The call is rejected, changes nothing and owes no response when: a handle is unknown, named twice or
// already closed, a range with bytes has a null source, or a range ends past the size given at open
// (InvalidParameterError); src_device is of an unknown type (UnsupportedDeviceType) or has a negative
// ordinal (InvalidDevice).
//
// A call with no ranges succeeds and owes no response, as for a read.
//
// UnknownError means the streamer failed inside the call. A submission it returns is still answered, one
// response per range. An object of the call may have missed its ranges: its commit fails, so discard it.
//
// SOURCE DEVICE - one per call, as for reads. For RUNAI_FILE_STREAMER_DEVICE_CUDA the sources are device
// pointers of that device, and the bytes are copied from the device straight into the upload. The copy
// runs on a stream of the streamer's own, which does not wait for the caller's streams: work the caller
// queued on a source must have ended before the call. The device is opened by the streamer's threads, as
// for reads, so the call leaves the caller's current context as it was. A device that cannot be opened,
// or a copy that fails, answers its range with a device error and fails the object. DeviceDriverError may
// mean a copy is still reading the source: do not free or change it.
int runai_file_streamer_write_request(
    void * streamer,
    RunaiFileStreamerSubmissionId * out_submission_id /* return parameter */,
    unsigned num_files,
    uint64_t * dst_handles,
    unsigned * num_ranges,
    size_t * dst_offsets,
    size_t * range_sizes,
    void ** src_ptrs,
    RunaiFileStreamerDevice src_device
);

// Ends one object: commit (nonzero) publishes it, discard (zero) drops it. The handle takes no more ranges.
//
// The result is ONE response, carrying *out_submission_id with file_index and index 0, returned after
// every range response of the object:
//   commit  : Success means the object exists. An error means the object was not published, unless the
//             store published it and its answer was lost: a caller that must know asks the store.
//             RetryableFileAccessError means the network or the store failed, so writing the object again
//             may succeed; FileAccessError means the store refused the object.
//   discard : Success means the upload has stopped. Ranges not yet copied are answered WriteDiscarded.
//
// A commit can be sent as soon as all bytes are handed over; the range responses need not have arrived.
// When a size was given at open and fewer bytes were handed over, a commit returns WriteIncomplete and the
// object stays open: send the missing ranges, or discard it.
//
// UnknownError means the streamer failed inside the call and the close did not start: the handle is still
// open and can be closed again. A submission it returns is answered with UnknownError.
//
// runai_file_streamer_end stops every upload that has not ended, and returns when they have ended. An upload
// is aborted, and ends when its store next asks for bytes or answers, unless a commit has already handed
// its last bytes to the store: that one ends only when the store has answered or its retries are spent. An
// object with no commit is not published. After a commit that was not answered the object may or may not
// exist, so wait for its response first.
int runai_file_streamer_write_close(
    void * streamer,
    RunaiFileStreamerSubmissionId * out_submission_id /* return parameter */,
    uint64_t dst_handle,
    int commit
);

#ifdef __cplusplus
}   // extern "C"
#endif

#endif // RUNAI_FILE_STREAMER_STREAMER_H
