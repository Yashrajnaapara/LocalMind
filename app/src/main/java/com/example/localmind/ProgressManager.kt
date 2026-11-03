package com.example.localmind

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.roundToInt

/**
 * Stores profile and learning progress on this device.
 *
 * Quiz scores are percentages so they can be shown directly by the dashboard chart.
 * A concept is counted once per distinct subject and chapter with a recorded quiz.
 */
class ProgressManager(context: Context) {
    private val preferences = context.applicationContext
        .getSharedPreferences(PREFERENCES_NAME, Context.MODE_PRIVATE)

    fun getUserName(): String = preferences.getString(KEY_USER_NAME, DEFAULT_USER_NAME)
        ?: DEFAULT_USER_NAME

    fun getUserClass(): String = preferences.getString(KEY_USER_CLASS, DEFAULT_USER_CLASS)
        ?: DEFAULT_USER_CLASS

    fun saveUserProfile(name: String, className: String) {
        preferences.edit()
            .putString(KEY_USER_NAME, name)
            .putString(KEY_USER_CLASS, className)
            .apply()
    }

    fun getDownloadedPdfSet(): Set<String> =
        preferences.getStringSet(KEY_DOWNLOADED_PDFS, emptySet()).orEmpty().toSet()

    fun getPdfsDownloaded(): Int = getDownloadedPdfSet().size

    fun addPdfDownloaded(fileName: String) {
        val updatedFiles = getDownloadedPdfSet().toMutableSet().apply { add(fileName) }
        preferences.edit().putStringSet(KEY_DOWNLOADED_PDFS, updatedFiles).apply()
    }

    fun getQuizzesTaken(): Int = readQuizHistory().size

    fun getQuizAverage(): Int {
        val history = readQuizHistory().filter { it.total > 0 }
        if (history.isEmpty()) return 0
        return history.map { it.score * 100f / it.total }.average().roundToInt()
    }

    fun getRecentScores(): List<Float> =
        readQuizHistory()
            .takeLast(5)
            .filter { it.total > 0 }
            .map { it.score * 100f / it.total }

    fun getConceptsExploredCount(): Int =
        readQuizHistory()
            .map { it.subject to it.chapter }
            .distinct()
            .size

    fun getStrongestSubject(): Pair<String, Int> {
        val strongest = readQuizHistory()
            .filter { it.total > 0 && it.subject.isNotBlank() }
            .groupBy { it.subject }
            .mapValues { (_, results) ->
                results.map { it.score * 100f / it.total }.average().roundToInt()
            }
            .maxByOrNull { it.value }
            ?: return "None" to 0

        return strongest.key to strongest.value
    }

    fun saveQuizResult(subject: String, chapter: String, score: Int, total: Int) {
        if (total <= 0) return

        val history = readQuizHistory()
        history += QuizResult(
            subject = subject,
            chapter = chapter,
            score = score.coerceIn(0, total),
            total = total,
            timestamp = System.currentTimeMillis()
        )

        val json = JSONArray().apply {
            history.forEach { result ->
                put(
                    JSONObject()
                        .put("subject", result.subject)
                        .put("chapter", result.chapter)
                        .put("score", result.score)
                        .put("total", result.total)
                        .put("timestamp", result.timestamp)
                )
            }
        }
        preferences.edit().putString(KEY_QUIZ_HISTORY, json.toString()).apply()
    }

    private fun readQuizHistory(): MutableList<QuizResult> {
        val rawHistory = preferences.getString(KEY_QUIZ_HISTORY, null) ?: return mutableListOf()
        return runCatching {
            val json = JSONArray(rawHistory)
            MutableList(json.length()) { index ->
                val item = json.getJSONObject(index)
                QuizResult(
                    subject = item.optString("subject"),
                    chapter = item.optString("chapter"),
                    score = item.optInt("score"),
                    total = item.optInt("total"),
                    timestamp = item.optLong("timestamp")
                )
            }
        }.getOrDefault(mutableListOf())
    }

    private data class QuizResult(
        val subject: String,
        val chapter: String,
        val score: Int,
        val total: Int,
        val timestamp: Long
    )

    private companion object {
        const val PREFERENCES_NAME = "localmind_progress"
        const val KEY_USER_NAME = "user_name"
        const val KEY_USER_CLASS = "user_class"
        const val KEY_DOWNLOADED_PDFS = "downloaded_pdfs"
        const val KEY_QUIZ_HISTORY = "quiz_history"

        const val DEFAULT_USER_NAME = "Learner"
        const val DEFAULT_USER_CLASS = "Class 9th"
    }
}
