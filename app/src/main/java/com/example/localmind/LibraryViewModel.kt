package com.example.localmind

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

/**
 * Data boundary for the course library. A Firebase-backed implementation can be
 * supplied later without coupling Compose screens to Firebase APIs.
 */
interface LibraryRepository {
    suspend fun getSubjectsForClass(className: String): List<SubjectFolder>
    suspend fun getFilesForClass(className: String): List<FirebaseFile>
    suspend fun getFilesForSubject(className: String, subject: String): List<FirebaseFile>
}

/** The app currently has no remote library or bundled course files. */
object EmptyLibraryRepository : LibraryRepository {
    override suspend fun getSubjectsForClass(className: String): List<SubjectFolder> = emptyList()

    override suspend fun getFilesForClass(className: String): List<FirebaseFile> = emptyList()

    override suspend fun getFilesForSubject(
        className: String,
        subject: String
    ): List<FirebaseFile> = emptyList()
}

class LibraryViewModel(
    private val repository: LibraryRepository = EmptyLibraryRepository
) : ViewModel() {
    private val _subjectList = MutableStateFlow<List<SubjectFolder>>(emptyList())
    val subjectList: StateFlow<List<SubjectFolder>> = _subjectList.asStateFlow()

    private val _fileList = MutableStateFlow<List<FirebaseFile>>(emptyList())
    val fileList: StateFlow<List<FirebaseFile>> = _fileList.asStateFlow()

    private var subjectsJob: Job? = null
    private var filesJob: Job? = null

    fun fetchSubjectsForClass(className: String) {
        subjectsJob?.cancel()
        _subjectList.value = emptyList()
        subjectsJob = viewModelScope.launch {
            _subjectList.value = runCatching {
                repository.getSubjectsForClass(className)
            }.getOrDefault(emptyList())
        }
    }

    fun fetchFilesForClass(className: String) {
        filesJob?.cancel()
        _fileList.value = emptyList()
        filesJob = viewModelScope.launch {
            _fileList.value = runCatching {
                repository.getFilesForClass(className)
            }.getOrDefault(emptyList())
        }
    }

    fun fetchFilesForSubject(className: String, subject: String) {
        filesJob?.cancel()
        _fileList.value = emptyList()
        filesJob = viewModelScope.launch {
            _fileList.value = runCatching {
                repository.getFilesForSubject(className, subject)
            }.getOrDefault(emptyList())
        }
    }
}
