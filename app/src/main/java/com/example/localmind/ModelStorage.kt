package com.example.localmind

import android.content.Context
import android.net.Uri
import android.os.StatFs
import android.provider.OpenableColumns
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption

data class ModelImportResult(
    val successful: Boolean,
    val message: String
)

/** Owns the app-private location and SAF import for the installed Gemma model. */
object ModelStorage {
    const val MODEL_FILE_NAME = "localmind-gemma2-q4_k_m.gguf"
    private const val MODEL_DIRECTORY_NAME = "models"
    private const val MIN_PLAUSIBLE_MODEL_BYTES = 100L * 1024L * 1024L
    private const val STORAGE_RESERVE_BYTES = 16L * 1024L * 1024L
    private const val COPY_BUFFER_SIZE = 1024 * 1024

    fun modelFile(context: Context): File =
        File(File(context.filesDir, MODEL_DIRECTORY_NAME), MODEL_FILE_NAME)

    fun isModelInstalled(context: Context): Boolean {
        val file = modelFile(context)
        return file.isFile &&
            file.length() >= MIN_PLAUSIBLE_MODEL_BYTES &&
            hasGgufMagic(file)
    }

    fun importModel(
        context: Context,
        source: Uri,
        onProgress: (copiedBytes: Long, totalBytes: Long?) -> Unit
    ): ModelImportResult {
        val appContext = context.applicationContext
        val resolver = appContext.contentResolver
        val (displayName, reportedSize) = getSourceMetadata(appContext, source)

        if (!displayName.endsWith(".gguf", ignoreCase = true)) {
            return ModelImportResult(false, "Select a GGUF model file.")
        }
        if (reportedSize != null && reportedSize < MIN_PLAUSIBLE_MODEL_BYTES) {
            return ModelImportResult(false, "The selected file is too small to be a valid Gemma 2 model.")
        }

        if (reportedSize != null && reportedSize > Long.MAX_VALUE - STORAGE_RESERVE_BYTES) {
            return ModelImportResult(false, "The reported model size is not valid.")
        }
        val minimumRequired = (reportedSize ?: MIN_PLAUSIBLE_MODEL_BYTES) + STORAGE_RESERVE_BYTES
        if (availableStorageBytes(appContext) < minimumRequired) {
            return ModelImportResult(
                false,
                "Not enough free storage. Free at least ${formatBytes(minimumRequired)} and try again."
            )
        }

        val modelDirectory = modelFile(appContext).parentFile
            ?: return ModelImportResult(false, "Could not access app model storage.")
        if (!modelDirectory.exists() && !modelDirectory.mkdirs()) {
            return ModelImportResult(false, "Could not create app model storage.")
        }

        var temporaryFile: File? = null
        var candidateCached = false
        return try {
            temporaryFile = File.createTempFile("localmind-import-", ".gguf.part", modelDirectory)
            val input = resolver.openInputStream(source)
                ?: return ModelImportResult(false, "Could not open the selected model file.")

            input.use { sourceStream ->
                FileOutputStream(temporaryFile).use { destinationStream ->
                    val buffer = ByteArray(COPY_BUFFER_SIZE)
                    var copiedBytes = 0L
                    var lastReportedBytes = 0L
                    while (true) {
                        val count = sourceStream.read(buffer)
                        if (count < 0) break
                        if (copiedBytes > Long.MAX_VALUE - count) {
                            throw IOException("The selected model file is too large to import.")
                        }
                        if (reportedSize != null && copiedBytes + count > reportedSize) {
                            throw IOException("The selected file grew while it was being copied.")
                        }

                        val availableNow = availableStorageBytes(appContext)
                        if (availableNow < count.toLong() ||
                            availableNow - count.toLong() < STORAGE_RESERVE_BYTES
                        ) {
                            throw IOException(
                                "Import stopped to preserve free app storage. Free more space and try again."
                            )
                        }

                        destinationStream.write(buffer, 0, count)
                        copiedBytes += count
                        if (copiedBytes - lastReportedBytes >= COPY_BUFFER_SIZE) {
                            onProgress(copiedBytes, reportedSize)
                            lastReportedBytes = copiedBytes
                        }
                    }
                    destinationStream.fd.sync()
                    onProgress(copiedBytes, reportedSize)
                }
            }

            val candidate = temporaryFile
            val copiedSize = candidate.length()
            if (copiedSize < MIN_PLAUSIBLE_MODEL_BYTES) {
                return ModelImportResult(false, "The copied file is too small to be a valid Gemma 2 model.")
            }
            if (reportedSize != null && copiedSize != reportedSize) {
                return ModelImportResult(false, "The model copy was incomplete. Please try importing it again.")
            }
            if (!hasGgufMagic(candidate)) {
                return ModelImportResult(false, "The selected file does not have a valid GGUF header.")
            }

            val destination = modelFile(appContext)
            LlamaBridge.validateModelForInstall(candidate.absolutePath, destination.absolutePath)
            candidateCached = true
            moveIntoPlace(candidate, destination)
            temporaryFile = null

            candidateCached = false
            ModelImportResult(true, "Gemma 2 model imported and validated successfully.")
        } catch (exception: Exception) {
            if (candidateCached) {
                runCatching { LlamaBridge.unloadModel() }
            }
            ModelImportResult(
                false,
                exception.message ?: "Could not import the model. Check storage and try again."
            )
        } finally {
            temporaryFile?.delete()
        }
    }

    private fun availableStorageBytes(context: Context): Long =
        runCatching { StatFs(context.filesDir.absolutePath).availableBytes }.getOrDefault(0L)

    private fun getSourceMetadata(context: Context, uri: Uri): Pair<String, Long?> {
        var displayName = uri.lastPathSegment ?: "model"
        var size: Long? = null

        runCatching {
            context.contentResolver.query(
                uri,
                arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE),
                null,
                null,
                null
            )?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val nameIndex = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (nameIndex >= 0) displayName = cursor.getString(nameIndex) ?: displayName
                    val sizeIndex = cursor.getColumnIndex(OpenableColumns.SIZE)
                    if (sizeIndex >= 0) {
                        val reported = cursor.getLong(sizeIndex)
                        if (reported > 0L) size = reported
                    }
                }
            }
        }
        return displayName to size
    }

    private fun hasGgufMagic(file: File): Boolean =
        runCatching {
            FileInputStream(file).use { input ->
                val header = ByteArray(4)
                input.read(header) == header.size &&
                    header.contentEquals(byteArrayOf('G'.code.toByte(), 'G'.code.toByte(), 'U'.code.toByte(), 'F'.code.toByte()))
            }
        }.getOrDefault(false)

    private fun moveIntoPlace(source: File, destination: File) {
        try {
            Files.move(
                source.toPath(),
                destination.toPath(),
                StandardCopyOption.ATOMIC_MOVE,
                StandardCopyOption.REPLACE_EXISTING
            )
        } catch (_: AtomicMoveNotSupportedException) {
            moveWithRollback(source, destination)
        } catch (_: java.nio.file.FileAlreadyExistsException) {
            moveWithRollback(source, destination)
        } catch (exception: IOException) {
            throw IOException("Could not install the imported model: ${exception.message}", exception)
        }
    }

    private fun moveWithRollback(source: File, destination: File) {
        if (!destination.exists()) {
            Files.move(source.toPath(), destination.toPath())
            return
        }

        val backup = File.createTempFile("localmind-previous-", ".gguf.backup", destination.parentFile)
        if (!backup.delete()) {
            throw IOException("Could not prepare a safe model replacement.")
        }
        Files.move(destination.toPath(), backup.toPath())
        try {
            Files.move(source.toPath(), destination.toPath())
        } catch (moveFailure: IOException) {
            destination.delete()
            try {
                Files.move(backup.toPath(), destination.toPath())
            } catch (restoreFailure: IOException) {
                moveFailure.addSuppressed(restoreFailure)
            }
            throw moveFailure
        }
        if (!backup.delete()) {
            backup.deleteOnExit()
        }
    }

    private fun formatBytes(bytes: Long): String {
        val gibibytes = bytes.toDouble() / (1024.0 * 1024.0 * 1024.0)
        return if (gibibytes >= 1.0) {
            "%.1f GB".format(java.util.Locale.ROOT, gibibytes)
        } else {
            "${bytes / (1024L * 1024L)} MB"
        }
    }
}
