// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Updated LocalTuneTheme with full Material3 tonal surface ladder and theme-aware semantic color tokens.

package dev.localtune.app.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color

@Immutable
data class SemanticColors(
    val loss: Color,
    val ppl: Color,
    val lr: Color,
    val rss: Color,
    val amber: Color,
    val neutral: Color,
    val compare: Color,
    val compareContainer: Color,
    val onCompareContainer: Color,
    val success: Color,
    val successContainer: Color,
    val onSuccessContainer: Color,
    val isDark: Boolean
)

private val LightSemanticColors = SemanticColors(
    loss = LossColor,
    ppl = PplColor,
    lr = LrColor,
    rss = RssColor,
    amber = AmberColor,
    neutral = SlateNeutral,
    compare = IndigoCompare,
    compareContainer = IndigoContainerLight,
    onCompareContainer = Color(0xFF1A2457),
    success = SageGreen,
    successContainer = SageContainerLight,
    onSuccessContainer = Color(0xFF0A392A),
    isDark = false
)

private val DarkSemanticColors = SemanticColors(
    loss = LossColorDark,
    ppl = PplColorDark,
    lr = LrColorDark,
    rss = RssColorDark,
    amber = AmberColorDark,
    neutral = SlateNeutralDark,
    compare = IndigoCompareDark,
    compareContainer = IndigoContainerDark,
    onCompareContainer = Color(0xFFDCE1FC),
    success = SageGreenDark,
    successContainer = SageContainerDark,
    onSuccessContainer = Color(0xFFB5EED8),
    isDark = true
)

val LocalSemanticColors = staticCompositionLocalOf { LightSemanticColors }

private val LightColors = lightColorScheme(
    primary = TealPrimary,
    onPrimary = Color.White,
    primaryContainer = TealContainerLight,
    onPrimaryContainer = TealOnContainerLight,
    secondary = SageGreen,
    onSecondary = Color.White,
    secondaryContainer = SageContainerLight,
    onSecondaryContainer = Color(0xFF0A392A),
    tertiary = IndigoCompare,
    onTertiary = Color.White,
    tertiaryContainer = IndigoContainerLight,
    onTertiaryContainer = Color(0xFF1A2457),
    error = LossColor,
    onError = Color.White,
    errorContainer = Color(0xFFFBE2E2),
    onErrorContainer = Color(0xFF6B1818),
    background = SlateCanvas,
    onBackground = SlateInk,
    surface = SlateSurface,
    onSurface = SlateInk,
    surfaceVariant = SlateSurfaceVariant,
    onSurfaceVariant = SlateInkSecondary,
    surfaceContainerLowest = SlateSurface,
    surfaceContainerLow = SlateSurfaceLow,
    surfaceContainer = SlateCanvas,
    surfaceContainerHigh = SlateSurfaceHigh,
    surfaceContainerHighest = SlateSurfaceVariant,
    outline = SlateOutline,
    outlineVariant = SlateOutlineSubtle
)

private val DarkColors = darkColorScheme(
    primary = TealPrimaryDark,
    onPrimary = Color(0xFF042B2D),
    primaryContainer = TealContainerDark,
    onPrimaryContainer = TealOnContainerDark,
    secondary = SageGreenDark,
    onSecondary = Color(0xFF052E21),
    secondaryContainer = SageContainerDark,
    onSecondaryContainer = Color(0xFFB5EED8),
    tertiary = IndigoCompareDark,
    onTertiary = Color(0xFF172053),
    tertiaryContainer = IndigoContainerDark,
    onTertiaryContainer = Color(0xFFDCE1FC),
    error = LossColorDark,
    onError = Color(0xFF561010),
    errorContainer = Color(0xFF5B2020),
    onErrorContainer = Color(0xFFFFDADA),
    background = NightCanvas,
    onBackground = NightInk,
    surface = NightSurface,
    onSurface = NightInk,
    surfaceVariant = NightSurfaceVariant,
    onSurfaceVariant = NightInkSecondary,
    surfaceContainerLowest = NightCanvas,
    surfaceContainerLow = NightSurfaceLow,
    surfaceContainer = NightSurface,
    surfaceContainerHigh = NightSurfaceHigh,
    surfaceContainerHighest = NightSurfaceVariant,
    outline = NightOutline,
    outlineVariant = NightOutlineSubtle
)

@Composable
fun LocalTuneTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit
) {
    val colorScheme = if (darkTheme) DarkColors else LightColors
    val semanticColors = if (darkTheme) DarkSemanticColors else LightSemanticColors
    CompositionLocalProvider(LocalSemanticColors provides semanticColors) {
        MaterialTheme(
            colorScheme = colorScheme,
            typography = AppTypography,
            content = content
        )
    }
}
