package com.example.localmind

/**
 * A real multiple-choice question. The answer index must refer to an option.
 */
data class QuizQuestion(
    val questionText: String,
    val options: List<String>,
    val correctAnswerIndex: Int
) {
    init {
        require(options.isNotEmpty()) { "A quiz question must have at least one option." }
        require(correctAnswerIndex in options.indices) {
            "correctAnswerIndex must refer to an existing option."
        }
    }
}

/** Data boundary for real, reviewed quiz content. */
interface QuizRepository {
    fun getQuestionsFor(
        className: String,
        subject: String,
        chapter: String
    ): List<QuizQuestion>
}

/** Used until a genuine offline question bank is added. */
object EmptyQuizRepository : QuizRepository {
    override fun getQuestionsFor(
        className: String,
        subject: String,
        chapter: String
    ): List<QuizQuestion> = emptyList()
}
