package com.example.localmind

/**
 * Serialized native inference bridge. The native side retains the model/context
 * until an explicit replacement or process shutdown.
 */
object LlamaBridge {
    init {
        System.loadLibrary("llama_bridge")
    }

    external fun generate(prompt: String, modelPath: String): String

    /** Loads and validates a staged Gemma model, retaining it under its future installed path. */
    external fun validateModelForInstall(stagedPath: String, installedPath: String)

    /** Releases the currently loaded native model after an intentional replacement. */
    external fun unloadModel()
}
