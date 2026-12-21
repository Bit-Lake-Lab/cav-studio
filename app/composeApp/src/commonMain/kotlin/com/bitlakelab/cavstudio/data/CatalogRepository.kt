package com.bitlakelab.cavstudio.data

import com.bitlakelab.cavstudio.api.StudioApi
import com.bitlakelab.cavstudio.model.Analysis
import com.bitlakelab.cavstudio.model.AnalyzeRequest
import com.bitlakelab.cavstudio.model.Architecture
import com.bitlakelab.cavstudio.model.ArchitectureSpec
import com.bitlakelab.cavstudio.model.CreateArchitecture
import com.bitlakelab.cavstudio.model.CreateDataset
import com.bitlakelab.cavstudio.model.CreateVersion
import com.bitlakelab.cavstudio.model.Dataset
import com.bitlakelab.cavstudio.model.DatasetOp
import com.bitlakelab.cavstudio.model.DatasetPreview
import com.bitlakelab.cavstudio.model.DatasetVersion
import com.bitlakelab.cavstudio.model.Template
import com.bitlakelab.cavstudio.model.VersionId
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

/** Datasets with their versions, saved architectures and templates (no events: read on demand). */
class CatalogRepository(private val api: StudioApi) {
    private val _datasets = MutableStateFlow<List<Dataset>>(emptyList())
    val datasets: StateFlow<List<Dataset>> = _datasets.asStateFlow()

    private val _architectures = MutableStateFlow<List<Architecture>>(emptyList())
    val architectures: StateFlow<List<Architecture>> = _architectures.asStateFlow()

    private val _templates = MutableStateFlow<List<Template>>(emptyList())
    val templates: StateFlow<List<Template>> = _templates.asStateFlow()

    private val previews = mutableMapOf<VersionId, DatasetPreview>()

    suspend fun refresh() {
        runCatching { _templates.value = api.templates() }
        runCatching { refreshDatasets() }
        runCatching { refreshArchitectures() }
    }

    suspend fun refreshDatasets() {
        _datasets.value = api.datasets().sortedByDescending { it.createdAt }
    }

    suspend fun refreshArchitectures() {
        _architectures.value = api.architectures().sortedByDescending { it.createdAt }
    }

    /** The version [id] and its dataset. */
    fun version(id: VersionId): Pair<Dataset, DatasetVersion>? {
        for (d in _datasets.value) d.versions.firstOrNull { it.id == id }?.let { return d to it }
        return null
    }

    suspend fun createDataset(request: CreateDataset): Dataset {
        val dataset = api.createDataset(request)
        _datasets.update { list -> listOf(dataset) + list.filterNot { it.id == dataset.id } }
        return dataset
    }

    suspend fun deleteDataset(id: String) {
        api.deleteDataset(id)
        _datasets.update { list -> list.filterNot { it.id == id } }
    }

    suspend fun createVersion(datasetId: String, from: VersionId, ops: List<DatasetOp>, label: String?): DatasetVersion {
        val version = api.createVersion(datasetId, CreateVersion(from, ops, label?.takeIf { it.isNotBlank() }))
        _datasets.update { list ->
            list.map { d ->
                if (d.id != datasetId) d
                else d.copy(versions = d.versions.filterNot { it.id == version.id } + version)
            }
        }
        return version
    }

    suspend fun preview(datasetId: String, versionId: VersionId, limit: Int = 20): DatasetPreview =
        previews[versionId]?.takeIf { it.records.size >= limit } ?: api.preview(datasetId, versionId, limit).also { previews[versionId] = it }

    suspend fun saveArchitecture(name: String, spec: ArchitectureSpec, source: String?): Architecture {
        val saved = api.createArchitecture(CreateArchitecture(name, spec, source))
        _architectures.update { list -> listOf(saved) + list.filterNot { it.id == saved.id } }
        return saved
    }

    suspend fun deleteArchitecture(id: String) {
        api.deleteArchitecture(id)
        _architectures.update { list -> list.filterNot { it.id == id } }
    }

    suspend fun analyze(request: AnalyzeRequest): Analysis = api.analyze(request)
}
