// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Rebranded to dev.localtune.app and switched to LocalTuneTheme following system appearance.

package dev.localtune.app

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import dev.localtune.app.ui.DashboardScreen
import dev.localtune.app.ui.theme.LocalTuneTheme
import dev.localtune.app.viewmodel.ExperimentViewModel

class MainActivity : ComponentActivity() {

    private val viewModel by viewModels<ExperimentViewModel>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            LocalTuneTheme {
                DashboardScreen(viewModel = viewModel)
            }
        }
    }
}
