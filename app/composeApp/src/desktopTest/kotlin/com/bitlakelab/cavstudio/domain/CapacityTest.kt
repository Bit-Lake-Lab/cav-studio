package com.bitlakelab.cavstudio.domain

import com.bitlakelab.cavstudio.model.Calibration
import com.bitlakelab.cavstudio.model.Device
import com.bitlakelab.cavstudio.model.DeviceKind
import com.bitlakelab.cavstudio.model.EngineInfo
import com.bitlakelab.cavstudio.model.EngineKind
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.testing.Samples
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

class CapacityTest {
    private val base = Samples.nodes.first { it.id == "n_nuc" }

    private fun node(id: String, calibration: Calibration?, vararg engines: EngineInfo) =
        base.copy(id = id, state = NodeState.Online, calibration = calibration, engines = engines.toList())

    private fun cpu(tflops: Double? = null) = EngineInfo(EngineKind.Native, "0.2.0", listOf(Device(DeviceKind.Cpu, "cpu", "CPU", tflops = tflops)))
    private fun torch(vararg devices: Device) = EngineInfo(EngineKind.Pytorch, "2.9.1", listOf(Device(DeviceKind.Cpu, "cpu", "CPU")) + devices)

    @Test
    fun cpuAndAcceleratorsAreSummedApart() {
        val c = Capacity.of(Samples.nodes.filter { it.state != NodeState.Offline })
        // 182.4 + 61.8 + 37.5 + 412 + 160 + 96 GFLOPS of CPU; the RTX 3060 and the M4 GPU
        assertEquals(949.7, c.cpuGflops, 1e-9)
        assertEquals(12.7 + 4.3, c.gpuTflops, 1e-9)
        assertEquals(2, c.gpuNodes)
    }

    @Test
    fun aNodeCountsTheAcceleratorItTrainsOn() {
        // the control trains on the first accelerator of the PyTorch engine, at its measured TFLOPS
        val two = node(
            "two", Calibration(100.0, 30.0, null, null, 0),
            cpu(), torch(Device(DeviceKind.Cuda, "cuda:0", "A", tflops = 10.0), Device(DeviceKind.Cuda, "cuda:1", "B", tflops = 30.0)),
        )
        assertEquals(10.0, Capacity.gpuTflops(two))
        // a device without a figure falls back to the calibration's, as engines::prior_flops does
        val unmeasured = node("u", Calibration(100.0, 7.5, null, null, 0), cpu(), torch(Device(DeviceKind.Mps, "mps", "M")))
        assertEquals(7.5, Capacity.gpuTflops(unmeasured))
        // an accelerator nobody measured is not counted: no number is made up
        val unknown = node("x", Calibration(100.0, null, null, null, 0), cpu(), torch(Device(DeviceKind.Rocm, "cuda:0", "R")))
        assertNull(Capacity.gpuTflops(unknown))
        assertEquals(0, Capacity.of(listOf(unknown)).gpuNodes)
        // a calibration figure without an accelerator to train on is not GPU capacity either
        assertNull(Capacity.gpuTflops(node("c", Calibration(100.0, 9.0, null, null, 0), cpu())))
    }

    @Test
    fun cpuComesFromTheCalibrationElseTheNativeDevice() {
        assertEquals(100.0, Capacity.cpuGflops(node("a", Calibration(100.0, null, null, null, 0), cpu(0.5))))
        assertEquals(500.0, Capacity.cpuGflops(node("b", null, cpu(0.5)))!!, 1e-9)
        assertNull(Capacity.cpuGflops(node("c", null, cpu())))
        assertEquals(Capacity(0.0, 0.0, 0), Capacity.of(emptyList<Node>()))
    }
}
