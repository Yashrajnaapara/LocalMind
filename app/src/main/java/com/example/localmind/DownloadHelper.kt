package com.example.localmind

import android.app.DownloadManager
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Environment
import org.json.JSONObject
import java.util.concurrent.ConcurrentHashMap

data class PdfDownloadResult(
    val successful: Boolean,
    val message: String,
    val downloadId: Long? = null
)

/**
 * Downloads PDFs into app-specific storage. Completion records survive process
 * death; a file is counted as downloaded only after DownloadManager confirms it.
 */
object DownloadHelper {
    private data class DownloadCheck(
        val result: PdfDownloadResult,
        val isTerminal: Boolean
    )

    private val callbacks = ConcurrentHashMap<Long, (PdfDownloadResult) -> Unit>()

    fun downloadPdf(
        context: Context,
        fileName: String,
        url: String,
        className: String,
        subject: String,
        onComplete: (PdfDownloadResult) -> Unit
    ) {
        val appContext = context.applicationContext
        val uri = runCatching { Uri.parse(url) }.getOrNull()
        if (uri == null || uri.scheme !in setOf("http", "https") || uri.host.isNullOrBlank()) {
            onComplete(PdfDownloadResult(false, "Invalid download URL."))
            return
        }

        val manager = appContext.getSystemService(DownloadManager::class.java)
        if (manager == null) {
            onComplete(PdfDownloadResult(false, "Download service is unavailable."))
            return
        }

        val safeName = safeFileName(fileName)
        val destinationName = "${safePathComponent(className)}-${safePathComponent(subject)}-$safeName"

        try {
            val request = DownloadManager.Request(uri)
                .setTitle(fileName)
                .setDescription("$className • $subject")
                .setMimeType("application/pdf")
                .setNotificationVisibility(
                    DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED
                )
                .setAllowedOverMetered(true)
                .setAllowedOverRoaming(false)
                .setDestinationInExternalFilesDir(
                    appContext,
                    Environment.DIRECTORY_DOWNLOADS,
                    destinationName
                )

            val downloadId = manager.enqueue(request)
            savePendingDownload(appContext, downloadId, fileName)
            callbacks[downloadId] = onComplete
        } catch (exception: Exception) {
            onComplete(
                PdfDownloadResult(
                    successful = false,
                    message = exception.message ?: "Could not start the download."
                )
            )
        }
    }

    internal fun onDownloadComplete(context: Context, downloadId: Long) {
        val appContext = context.applicationContext
        val preferences = appContext.getSharedPreferences(PREFERENCES_NAME, Context.MODE_PRIVATE)
        val fileName = preferences.getString(pendingKey(downloadId), null) ?: return
        val check = queryResult(appContext, downloadId) ?: return
        if (!check.isTerminal) return

        preferences.edit().remove(pendingKey(downloadId)).apply()
        if (check.result.successful) {
            ProgressManager(appContext).addPdfDownloaded(fileName)
        }
        callbacks.remove(downloadId)?.let { callback ->
            runCatching { callback(check.result) }
        }
    }

    private fun savePendingDownload(context: Context, downloadId: Long, fileName: String) {
        // Commit so the static completion receiver can recover this entry after
        // Android recreates the process to deliver the completion broadcast.
        context.getSharedPreferences(PREFERENCES_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(pendingKey(downloadId), fileName)
            .commit()
    }

    private fun queryResult(context: Context, downloadId: Long): DownloadCheck? {
        val manager = context.getSystemService(DownloadManager::class.java)
            ?: return DownloadCheck(
                PdfDownloadResult(false, "Download service is unavailable.", downloadId),
                isTerminal = true
            )

        return runCatching {
            val cursor = manager.query(DownloadManager.Query().setFilterById(downloadId))
                ?: return@runCatching DownloadCheck(
                    PdfDownloadResult(false, "Could not verify the download.", downloadId),
                    isTerminal = true
                )

            cursor.use {
                if (!it.moveToFirst()) {
                    return@use DownloadCheck(
                        PdfDownloadResult(false, "Download record was not found.", downloadId),
                        isTerminal = true
                    )
                }

                val status = it.getInt(it.getColumnIndexOrThrow(DownloadManager.COLUMN_STATUS))
                when (status) {
                    DownloadManager.STATUS_PENDING,
                    DownloadManager.STATUS_RUNNING,
                    DownloadManager.STATUS_PAUSED -> null

                    DownloadManager.STATUS_SUCCESSFUL -> {
                        val localUri = it.getString(
                            it.getColumnIndexOrThrow(DownloadManager.COLUMN_LOCAL_URI)
                        )
                        if (localUri.isNullOrBlank()) {
                            DownloadCheck(
                                PdfDownloadResult(
                                    false,
                                    "Download completed without a local file.",
                                    downloadId
                                ),
                                isTerminal = true
                            )
                        } else {
                            DownloadCheck(
                                PdfDownloadResult(true, "Download completed.", downloadId),
                                isTerminal = true
                            )
                        }
                    }

                    else -> {
                        val reason = it.getInt(
                            it.getColumnIndexOrThrow(DownloadManager.COLUMN_REASON)
                        )
                        DownloadCheck(
                            PdfDownloadResult(false, downloadFailureMessage(reason), downloadId),
                            isTerminal = true
                        )
                    }
                }
            }
        }.getOrElse {
            DownloadCheck(
                PdfDownloadResult(
                    false,
                    it.message ?: "Could not verify the download.",
                    downloadId
                ),
                isTerminal = true
            )
        }
    }

    private fun downloadFailureMessage(reason: Int): String = when (reason) {
        DownloadManager.ERROR_INSUFFICIENT_SPACE -> "Not enough storage space for the PDF."
        DownloadManager.ERROR_DEVICE_NOT_FOUND -> "Download storage is unavailable."
        DownloadManager.ERROR_FILE_ALREADY_EXISTS -> "A file with this name already exists."
        DownloadManager.ERROR_CANNOT_RESUME -> "The download could not be resumed."
        else -> "PDF download failed (error $reason)."
    }

    private fun safePathComponent(value: String): String =
        value.substringAfterLast('/').substringAfterLast('\\')
            .replace(Regex("[^A-Za-z0-9._-]"), "_")
            .trim('.', '_')
            .take(80)
            .ifBlank { "download" }

    private fun safeFileName(value: String): String {
        val baseName = safePathComponent(value).take(96)
        return if (baseName.endsWith(".pdf", ignoreCase = true)) baseName else "$baseName.pdf"
    }

    private fun pendingKey(downloadId: Long): String = "pending_$downloadId"

    private const val PREFERENCES_NAME = "localmind_download_queue"
}

/** Receives DownloadManager's protected completion event, including after process recreation. */
class PdfDownloadCompletionReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        if (intent.action != DownloadManager.ACTION_DOWNLOAD_COMPLETE) return
        val downloadId = intent.getLongExtra(DownloadManager.EXTRA_DOWNLOAD_ID, -1L)
        if (downloadId >= 0L) DownloadHelper.onDownloadComplete(context, downloadId)
    }
}
