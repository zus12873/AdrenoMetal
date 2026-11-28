// SPDX-License-Identifier: MIT
// Host microbenchmark for AdrenoMetal m2v recording + encode-worker overhead.
// Drives 10,000 WindowServer-shaped render-encoder cycles (1,000 command buffers x 10 passes x 2 draws = 20,000 draws)
// and reports recording-thread CPU us, instructions/cycles, encode-worker CPU us, Objective-C message sends,
// ARC retains/releases, @synchronized entries, lock acquisitions, weak-table calls, and heap allocations.
// Invoke via a symlink named "WindowServer" (or "backboardd") to enable gEncodeThread=true, or as "record_cost_host"
// for inline gEncodeThread=false mode.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mach/mach.h>
#include <pthread.h>
#include <time.h>
#include <vector>
#include "../NativeBridgeMetalFrontend.h"
#include "NativeMetalObjects.h"

extern "C" {
struct nmb_record_count {
    uint64_t sends;
    uint64_t retains;
    uint64_t syncs;
    uint64_t locks;
    uint64_t mallocs;
    uint64_t frees;
    uint64_t weaks;
};
void nmb_record_count_start(void);
void nmb_record_count_stop(struct nmb_record_count *out);
int thread_selfcounts(int type, void *buf, size_t nbytes);
}

static double namedThreadCpuUs(const char *wanted) {
    thread_act_array_t threads = nullptr;
    mach_msg_type_number_t count = 0;
    if (task_threads(mach_task_self(), &threads, &count) != KERN_SUCCESS) return 0.0;
    double totalUs = 0.0;
    for (mach_msg_type_number_t i = 0; i < count; ++i) {
        pthread_t pt = pthread_from_mach_thread_np(threads[i]);
        char name[64] = {};
        if (pt && pthread_getname_np(pt, name, sizeof name) == 0 && std::strcmp(name, wanted) == 0) {
            thread_basic_info_data_t info = {};
            mach_msg_type_number_t infoCount = THREAD_BASIC_INFO_COUNT;
            if (thread_info(threads[i], THREAD_BASIC_INFO, reinterpret_cast<thread_info_t>(&info), &infoCount) == KERN_SUCCESS) {
                totalUs += double(info.user_time.seconds + info.system_time.seconds) * 1e6 +
                           double(info.user_time.microseconds + info.system_time.microseconds);
            }
        }
        mach_port_deallocate(mach_task_self(), threads[i]);
    }
    vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(threads), count * sizeof(thread_act_t));
    return totalUs;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <vulkan-loader> <cache-dir> [encoder-cycles=10000]\n", argv[0]);
        return 2;
    }
    const int totalCycles = argc >= 4 ? std::max(100, std::atoi(argv[3])) : 10000;
    const int passesPerCb = 10;
    const int totalCbs = totalCycles / passesPerCb;

    @autoreleasepool {
        id<MTLDevice> device = native_bridge_metal_open(argv[1], argv[2], 0, nullptr);
        if (!device) {
            std::fprintf(stderr, "FAIL native_bridge_metal_open: %s\n", nmb_last_error());
            return 2;
        }
        size_t airLen = 0;
        const void *air = nmb_fixture_air(&airLen);
        id<MTLLibrary> library = native_bridge_metal_library_with_air(air, airLen);
        if (!library) return 2;

        MTLRenderPipelineDescriptor *rpd = [MTLRenderPipelineDescriptor new];
        rpd.vertexFunction = [library newFunctionWithName:@"colored_vertex"];
        rpd.fragmentFunction = [library newFunctionWithName:@"sampled_fragment"];
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        NSError *error = nil;
        id<MTLRenderPipelineState> rps = [device newRenderPipelineStateWithDescriptor:rpd error:&error];
        if (!rps) {
            std::fprintf(stderr, "FAIL pipeline: %s\n", error.localizedDescription.UTF8String ?: "?");
            return 2;
        }

        MTLDepthStencilDescriptor *dsd = [MTLDepthStencilDescriptor new];
        dsd.depthCompareFunction = MTLCompareFunctionAlways;
        dsd.depthWriteEnabled = NO;
        id<MTLDepthStencilState> dss = [device newDepthStencilStateWithDescriptor:dsd];

        MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
        sd.minFilter = MTLSamplerMinMagFilterLinear;
        sd.magFilter = MTLSamplerMinMagFilterLinear;
        id<MTLSamplerState> sampler = [device newSamplerStateWithDescriptor:sd];

        constexpr int kTargets = 4;
        constexpr int kSampled = 16;
        std::vector<id<MTLTexture>> targets(kTargets), sampled(kSampled);
        for (int i = 0; i < kTargets; ++i) {
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:256 height:256 mipmapped:NO];
            td.storageMode = MTLStorageModePrivate;
            td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            targets[i] = [device newTextureWithDescriptor:td];
        }
        for (int i = 0; i < kSampled; ++i) {
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
            td.storageMode = MTLStorageModePrivate;
            td.usage = MTLTextureUsageShaderRead;
            sampled[i] = [device newTextureWithDescriptor:td];
        }

        static const float kPositions[12][2] = {
            {-1, 1}, {0, 1}, {-1, 0}, {0, 1}, {0, 0}, {-1, 0},
            {0, 0}, {1, 0}, {0, -1}, {1, 0}, {1, -1}, {0, -1},
        };
        static const float kColors[6][4] = {
            {1, 0.2f, 0, 1}, {1, 0.2f, 0, 1}, {1, 0.2f, 0, 1},
            {0, 0.6f, 1, 1}, {0, 0.6f, 1, 1}, {0, 0.6f, 1, 1},
        };
        static const uint16_t kIndices[6] = {0, 1, 2, 3, 4, 5};
        id<MTLBuffer> posBuf = [device newBufferWithBytes:kPositions length:sizeof(kPositions) options:MTLResourceStorageModeShared];
        id<MTLBuffer> idxBuf = [device newBufferWithBytes:kIndices length:sizeof(kIndices) options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> queue = [device newCommandQueue];

        std::vector<MTLRenderPassDescriptor *> passes(kTargets);
        for (int i = 0; i < kTargets; ++i) {
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = targets[i];
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(0.1, 0.2, 0.3, 1.0);
            passes[i] = rp;
        }

        auto encodeFrame = [&](id<MTLCommandBuffer> cb, int cbIdx) {
            for (int p = 0; p < passesPerCb; ++p) {
                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:passes[(cbIdx + p) & (kTargets - 1)]];
                [enc setRenderPipelineState:rps];
                [enc setDepthStencilState:dss];
                [enc setCullMode:MTLCullModeBack];
                [enc setFrontFacingWinding:MTLWindingCounterClockwise];
                const MTLViewport vp = {0.0, 0.0, 256.0, 256.0, 0.0, 1.0};
                [enc setViewport:vp];
                const MTLScissorRect sc0 = {0, 0, 128, 128};
                [enc setScissorRect:sc0];

                [enc setVertexBuffer:posBuf offset:0 atIndex:0];
                [enc setVertexBufferOffset:0 atIndex:0];
                [enc setVertexBytes:kColors length:sizeof(kColors) atIndex:1];
                [enc setFragmentTexture:sampled[(cbIdx * 3 + p) & (kSampled - 1)] atIndex:0];
                [enc setFragmentSamplerState:sampler atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];

                const MTLScissorRect sc1 = {64, 64, 128, 128};
                [enc setScissorRects:&sc1 count:1];
                [enc setVertexBufferOffset:sizeof(float) * 12 atIndex:0];
                [enc setVertexBytes:kColors length:sizeof(kColors) atIndex:1];
                [enc setFragmentTexture:sampled[(cbIdx * 3 + p + 1) & (kSampled - 1)] atIndex:0];
                [enc setFragmentSamplerState:sampler atIndex:0];
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16 indexBuffer:idxBuf indexBufferOffset:0];

                [enc endEncoding];
            }
        };

        // Warmup (primes Vulkan renderpasses, pipelines, descriptor pools, and EncodeBatch chunks).
        for (int w = 0; w < 16; ++w) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                encodeFrame(cb, w);
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    std::fprintf(stderr, "FAIL warmup status=%lu\n", (unsigned long)cb.status);
                    return 1;
                }
            }
        }

        const double workerBeforeUs = namedThreadCpuUs("native-metal-encode");
        const uint64_t wallStartNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        double recordCpuUs = 0.0;
        uint64_t totalInstr = 0, totalCyclesCount = 0;
        nmb_record_count totals = {};
        std::vector<id<MTLCommandBuffer>> inFlight;
        inFlight.reserve(4);

        for (int cbIdx = 0; cbIdx < totalCbs; ++cbIdx) {
            @autoreleasepool {
                uint64_t sc0[2] = {}, sc1[2] = {};
                thread_selfcounts(1, sc0, sizeof sc0);
                nmb_record_count_start();
                const uint64_t t0 = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);

                id<MTLCommandBuffer> cb = [queue commandBuffer];
                encodeFrame(cb, cbIdx);
                [cb commit];

                const uint64_t dt = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - t0;
                nmb_record_count step = {};
                nmb_record_count_stop(&step);
                thread_selfcounts(1, sc1, sizeof sc1);

                recordCpuUs += double(dt) / 1000.0;
                totalInstr += sc1[0] - sc0[0];
                totalCyclesCount += sc1[1] - sc0[1];
                totals.sends += step.sends;
                totals.retains += step.retains;
                totals.syncs += step.syncs;
                totals.locks += step.locks;
                totals.mallocs += step.mallocs;
                totals.frees += step.frees;
                totals.weaks += step.weaks;

                inFlight.push_back(cb);
                if (inFlight.size() == 4) {
                    for (id<MTLCommandBuffer> h : inFlight) {
                        [h waitUntilCompleted];
                        if (h.status != MTLCommandBufferStatusCompleted) return 1;
                    }
                    inFlight.clear();
                }
            }
        }
        for (id<MTLCommandBuffer> h : inFlight) {
            [h waitUntilCompleted];
            if (h.status != MTLCommandBufferStatusCompleted) return 1;
        }
        const uint64_t wallNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - wallStartNs;
        const double workerCpuUs = namedThreadCpuUs("native-metal-encode") - workerBeforeUs;
        const int actualCycles = totalCbs * passesPerCb;
        const int actualDraws = actualCycles * 2;

        std::printf(
            "BENCH prog=%s cycles=%d draws=%d | wall=%.1f ms | rec_cpu=%.1f ms (%.2f us/enc, %.0f instr/enc, %.0f cyc/enc) | "
            "wrk_cpu=%.1f ms (%.2f us/enc) | sends=%llu (%.1f/enc) retains=%llu (%.1f/enc) syncs=%llu locks=%llu "
            "mallocs=%llu (%.2f/enc) weaks=%llu\n",
            getprogname(), actualCycles, actualDraws, double(wallNs) / 1e6,
            recordCpuUs / 1000.0, recordCpuUs / actualCycles, double(totalInstr) / actualCycles, double(totalCyclesCount) / actualCycles,
            workerCpuUs / 1000.0, workerCpuUs / actualCycles,
            (unsigned long long)totals.sends, double(totals.sends) / actualCycles,
            (unsigned long long)totals.retains, double(totals.retains) / actualCycles,
            (unsigned long long)totals.syncs, (unsigned long long)totals.locks,
            (unsigned long long)totals.mallocs, double(totals.mallocs) / actualCycles,
            (unsigned long long)totals.weaks);
        std::puts("PASS: record_cost_host completed all encoder cycles");
    }
    return 0;
}
