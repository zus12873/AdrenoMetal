// SPDX-License-Identifier: MIT
// A blocked completed handler must not hold waitUntilScheduled. No hardware timing claim:
// the semaphores create a deterministic distinction between scheduling and completion.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <atomic>
#include <cstdio>
#include <initializer_list>
#include "../NativeBridgeMetalFrontend.h"

static dispatch_time_t deadline() {return dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC);}
__attribute__((noinline)) static id nothing() {return nil;}
@protocol CompletionQueue
- (void)setCompletionQueue:(dispatch_queue_t)queue;
@end

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    @autoreleasepool {
        id<MTLDevice> device = native_bridge_metal_open(argv[1], argv[2], 0x6e6d62, nullptr);
        if (!device) return 2;
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLBuffer> buffer = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
        if (!queue || !buffer) return 2;
        for (unsigned variant : {0u, 1u, 2u, 3u}) {
            const bool refused = variant == 1 || variant == 3;
            [(id<CompletionQueue>)queue setCompletionQueue:variant == 2 ? dispatch_queue_create("scheduled-test", DISPATCH_QUEUE_SERIAL) : nil];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            auto entered = dispatch_semaphore_create(0), release = dispatch_semaphore_create(0);
            auto returned = dispatch_semaphore_create(0);
            std::atomic<unsigned> scheduledCount{0}, completedCount{0};
            auto scheduled = &scheduledCount, completed = &completedCount;
            [cb addScheduledHandler:^(id<MTLCommandBuffer> command) {
                // This also catches callbacks deferred to Completed by the frontend.
                if (command.status == MTLCommandBufferStatusScheduled) ++*scheduled;
            }];
            [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
                ++*completed;
                dispatch_semaphore_signal(entered);
                dispatch_semaphore_wait(release, deadline());
            }];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            if (variant == 1) {
                // A frontend encoding failure has no scheduling event to announce.
                [blit fillBuffer:(id<MTLBuffer>)nothing() range:NSMakeRange(0, 16) value:0];
            } else {
                [blit fillBuffer:buffer range:NSMakeRange(0, 256) value:0x5a];
            }
            if (variant != 3) [blit endEncoding];   // variant 3: runtime refuses commit with an encoder open
            [cb commit];
            if (dispatch_semaphore_wait(entered, deadline())) {std::puts("FAIL completion never arrived");return 1;}
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
                [cb waitUntilScheduled];
                dispatch_semaphore_signal(returned);
            });
            const bool independent = dispatch_semaphore_wait(returned, dispatch_time(DISPATCH_TIME_NOW, 300 * NSEC_PER_MSEC)) == 0;
            dispatch_semaphore_signal(release);
            if (!independent && dispatch_semaphore_wait(returned, deadline())) {std::puts("FAIL scheduled wait stuck");return 1;}
            [cb waitUntilCompleted];
            if (variant == 3) [blit endEncoding];
            if (!independent || completedCount != 1 || scheduledCount != (refused ? 0u : 1u) ||
                cb.status != (refused ? MTLCommandBufferStatusError : MTLCommandBufferStatusCompleted)) {
                std::printf("FAIL variant=%u independent=%d scheduled=%u completed=%u status=%lu\n",
                    variant, independent, scheduledCount.load(), completedCount.load(), (unsigned long)cb.status);
                return 1;
            }
        }
        // Variant 4: transaction-presented IOSurface writes (presentsWithTransaction=YES, no presentDrawable:) wait for
        // actual GPU surface completion inside waitUntilScheduled without waiting for a blocked completed handler.
        {
            NSDictionary *props = @{
                (id)kIOSurfaceWidth: @64,
                (id)kIOSurfaceHeight: @64,
                (id)kIOSurfaceBytesPerElement: @4,
                (id)kIOSurfaceBytesPerRow: @256,
                (id)kIOSurfaceAllocSize: @(64 * 256),
                (id)kIOSurfacePixelFormat: @(0x42475241), // 'BGRA'
            };
            IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef)props);
            if (!surface) {std::puts("FAIL IOSurfaceCreate"); return 2;}
            IOSurfaceLock(surface, 0, nullptr);
            std::memset(IOSurfaceGetBaseAddress(surface), 0, 64 * 256);
            IOSurfaceUnlock(surface, 0, nullptr);
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:64 mipmapped:NO];
            td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            id<MTLTexture> tex = [device newTextureWithDescriptor:td iosurface:surface plane:0];
            if (!tex) {CFRelease(surface); std::puts("FAIL newTextureWithDescriptor:iosurface:"); return 2;}

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            auto entered = dispatch_semaphore_create(0), release = dispatch_semaphore_create(0);
            auto returned = dispatch_semaphore_create(0);
            [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
                dispatch_semaphore_signal(entered);
                dispatch_semaphore_wait(release, deadline());
            }];
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = tex;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 1.0, 0.0, 1.0); // BGRA: 0, 255, 0, 255
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            [enc endEncoding];
            [cb commit];
            if (dispatch_semaphore_wait(entered, deadline())) {CFRelease(surface); std::puts("FAIL surface completion never arrived"); return 1;}
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
                [cb waitUntilScheduled];
                dispatch_semaphore_signal(returned);
            });
            const bool independent = dispatch_semaphore_wait(returned, dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC)) == 0;
            IOSurfaceLock(surface, kIOSurfaceLockReadOnly, nullptr);
            const uint8_t *px = static_cast<const uint8_t *>(IOSurfaceGetBaseAddress(surface));
            const bool written = px[0] == 0 && px[1] == 255 && px[2] == 0 && px[3] == 255;
            IOSurfaceUnlock(surface, kIOSurfaceLockReadOnly, nullptr);
            dispatch_semaphore_signal(release);
            [cb waitUntilCompleted];
            // Variant 5: an empty nativePresentation command buffer (useResource:Write with 0 GPU commands)
            // must also return from waitUntilScheduled while m2v-complete is blocked in an earlier completedHandler.
            id<MTLCommandBuffer> blocker = [queue commandBuffer];
            auto blockEntered = dispatch_semaphore_create(0), blockRelease = dispatch_semaphore_create(0);
            auto emptyReturned = dispatch_semaphore_create(0);
            [blocker addCompletedHandler:^(id<MTLCommandBuffer>) {
                dispatch_semaphore_signal(blockEntered);
                dispatch_semaphore_wait(blockRelease, deadline());
            }];
            id<MTLBlitCommandEncoder> bblit = [blocker blitCommandEncoder];
            [bblit fillBuffer:buffer range:NSMakeRange(0, 16) value:0x11];
            [bblit endEncoding];
            [blocker commit];
            if (dispatch_semaphore_wait(blockEntered, deadline())) {
                CFRelease(surface);
                std::puts("FAIL blocker completion never arrived");
                return 1;
            }
            id<MTLCommandBuffer> zeroGpuCb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> comp = [zeroGpuCb computeCommandEncoder];
            [comp useResource:tex usage:MTLResourceUsageWrite];
            [comp endEncoding];
            [zeroGpuCb commit];
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
                [zeroGpuCb waitUntilScheduled];
                dispatch_semaphore_signal(emptyReturned);
            });
            const bool emptyIndependent =
                dispatch_semaphore_wait(emptyReturned, dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC)) == 0;
            dispatch_semaphore_signal(blockRelease);
            [blocker waitUntilCompleted];
            [zeroGpuCb waitUntilCompleted];
            CFRelease(surface);
            if (!independent || !written || !emptyIndependent) {
                std::printf("FAIL transaction surface sync independent=%d written=%d emptyIndependent=%d\n",
                            independent, written, emptyIndependent);
                return 1;
            }
        }
        std::puts("PASS: scheduling precedes completion on runtime/serial queues; scheduled waits ignore blocked completed handlers; transaction IOSurface writes land before waitUntilScheduled returns");
    }
}
