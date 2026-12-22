package com.bitlakelab.cavstudio.domain

import com.bitlakelab.cavstudio.model.DeviceKind
import com.bitlakelab.cavstudio.model.EngineKind
import com.bitlakelab.cavstudio.model.Node

/**
 * What a set of nodes can compute, from what they report: CPU GFLOPS (calibration) and accelerator
 * TFLOPS (CUDA, ROCm, MPS, XPU), kept apart because they are measured in different precisions.
 */
data class Capacity(
    val cpuGflops: Double,
    val gpuTflops: Double,
    /** Nodes with an accelerator that reports a throughput. */
    val gpuNodes: Int,
) {
    companion object {
        fun of(nodes: Collection<Node>): Capacity {
            var cpu = 0.0
            var gpu = 0.0
            var gpuNodes = 0
            for (n in nodes) {
                cpu += cpuGflops(n) ?: 0.0
                gpuTflops(n)?.let { gpu += it; gpuNodes++ }
            }
            return Capacity(cpu, gpu, gpuNodes)
        }

        /** The calibration's CPU figure, else the TFLOPS of the native engine's CPU device. */
        fun cpuGflops(n: Node): Double? =
            n.calibration?.cpuGflops?.takeIf { it > 0 }
                ?: n.engines.firstOrNull { it.kind == EngineKind.Native }?.devices
                    ?.firstOrNull { it.kind == DeviceKind.Cpu }?.tflops?.takeIf { it > 0 }?.times(1000)

        /**
         * The accelerator the node trains on, as the control picks it (`engines::torch_accelerator`,
         * the first non-CPU device of its PyTorch engine), at that device's measured TFLOPS, else the
         * calibration's accelerator figure (`engines::prior_flops`). `null` without an accelerator or
         * without a figure for it.
         */
        fun gpuTflops(n: Node): Double? {
            val device = n.engines.firstOrNull { it.kind == EngineKind.Pytorch }?.devices?.firstOrNull { it.kind != DeviceKind.Cpu } ?: return null
            return device.tflops?.takeIf { it > 0 } ?: n.calibration?.acceleratorTflops?.takeIf { it > 0 }
        }
    }
}
