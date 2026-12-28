package com.bitlakelab.cavstudio.data

import com.bitlakelab.cavstudio.model.BaseSource
import com.bitlakelab.cavstudio.model.PretrainedBase
import com.bitlakelab.cavstudio.model.CreateBase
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
import com.bitlakelab.cavstudio.model.DatasetVersion
import com.bitlakelab.cavstudio.model.Template
import com.bitlakelab.cavstudio.model.VersionId

/**
 * Datasets, versions, architectures and templates: listed page by page by the screens; this
 * keeps the ones seen lately by id (to name a run's data or architecture) and does the actions.
 */
class CatalogRepository(private val api: StudioApi) {
    val datasets = Directory<Dataset>(capacity = 500, key = { it.id }, fetch = { api.dataset(it) })

    /** Versions by id, with the dataset they belong to (filled as screens load them). */
    val versions = Directory<DatasetVersion>(capacity = 2_000, key = { it.id }, fetch = { error("versions are read through their dataset") })

    val templates = Directory<Template>(capacity = 200, key = { it.id }, fetch = { api.template(it) })

    /** The version [id] and its dataset, when seen. */
    fun version(id: VersionId): Pair<Dataset, DatasetVersion>? {
        val v = versions[id] ?: return null
        val d = datasets[v.datasetId] ?: return null
        return d to v
    }

    fun seenDatasets(list: List<Dataset>) {
        datasets.putAll(list)
        versions.putAll(list.flatMap { listOfNotNull(it.first, it.latest) })
    }

    fun seenVersions(list: List<DatasetVersion>) = versions.putAll(list)

    /** Reads a version a run names when it is not known yet (its dataset is not, either). */
    suspend fun ensureVersion(datasetId: String?, versionId: VersionId) {
        if (versions[versionId] != null || datasetId == null) return
        runCatching { api.version(datasetId, versionId) }.onSuccess { versions.put(it) }
        datasets.ensure(listOf(datasetId))
    }

    suspend fun createBase(name: String, path: String): PretrainedBase = api.createBase(CreateBase(name, BaseSource.Path(path)))

    suspend fun deleteBase(id: String) = api.deleteBase(id)

    suspend fun createDataset(request: CreateDataset): Dataset =
        api.createDataset(request).also { seenDatasets(listOf(it)) }

    suspend fun deleteDataset(id: String) {
        api.deleteDataset(id)
        datasets.remove(id)
    }

    suspend fun createVersion(datasetId: String, from: VersionId, ops: List<DatasetOp>, label: String?): DatasetVersion {
        val version = api.createVersion(datasetId, CreateVersion(from, ops, label?.takeIf { it.isNotBlank() }))
        versions.put(version)
        val d = datasets[datasetId]
        if (d != null) datasets.put(d.copy(versionCount = d.versionCount + 1, latest = version)) else datasets.ensure(listOf(datasetId))
        return version
    }

    suspend fun saveArchitecture(name: String, spec: ArchitectureSpec, source: String?): Architecture =
        api.createArchitecture(CreateArchitecture(name, spec, source))

    suspend fun deleteArchitecture(id: String) = api.deleteArchitecture(id)

    suspend fun analyze(request: AnalyzeRequest): Analysis = api.analyze(request)
}
