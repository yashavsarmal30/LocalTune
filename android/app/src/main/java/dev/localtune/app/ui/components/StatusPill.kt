// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Updated StatusPill to use theme-aware semantic colors, hairline border, and non-color-only symbols.

package dev.localtune.app.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.ErrorOutline
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.unit.dp
import dev.localtune.app.model.RunStatus
import dev.localtune.app.ui.theme.LocalSemanticColors

@Composable
fun StatusPill(status: RunStatus, modifier: Modifier = Modifier) {
    val semantic = LocalSemanticColors.current
    val (label, color) = when (status) {
        RunStatus.IDLE -> "Idle" to semantic.neutral
        RunStatus.RUNNING -> "Running" to semantic.success
        RunStatus.COMPLETED -> "Completed" to MaterialTheme.colorScheme.primary
        RunStatus.FAILED -> "Failed" to semantic.loss
    }

    val shape = RoundedCornerShape(50)
    Row(
        modifier = modifier
            .clip(shape)
            .background(color.copy(alpha = 0.13f))
            .border(1.dp, color.copy(alpha = 0.28f), shape)
            .padding(horizontal = 9.dp, vertical = 4.dp),
        horizontalArrangement = Arrangement.spacedBy(5.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        when (status) {
            RunStatus.COMPLETED -> Icon(
                imageVector = Icons.Rounded.Check,
                contentDescription = null,
                tint = color,
                modifier = Modifier.size(12.dp)
            )
            RunStatus.FAILED -> Icon(
                imageVector = Icons.Rounded.ErrorOutline,
                contentDescription = null,
                tint = color,
                modifier = Modifier.size(12.dp)
            )
            RunStatus.RUNNING -> Box(
                modifier = Modifier
                    .size(7.dp)
                    .clip(CircleShape)
                    .background(color)
            )
            RunStatus.IDLE -> Box(
                modifier = Modifier
                    .size(7.dp)
                    .clip(CircleShape)
                    .border(1.5.dp, color, CircleShape)
            )
        }
        Text(
            text = label,
            style = MaterialTheme.typography.labelLarge,
            color = color,
            maxLines = 1
        )
    }
}
