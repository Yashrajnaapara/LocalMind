package com.example.localmind

/**
 * A library document record. [size] is display-ready metadata supplied by a future
 * library source, and may be blank when the source does not provide it.
 */
data class FirebaseFile(
    val title: String,
    val size: String = "",
    val downloadUrl: String
)

/** A subject entry shown in the course grid. */
data class SubjectFolder(
    val name: String,
    val fileCount: Int
)
