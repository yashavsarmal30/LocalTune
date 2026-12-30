// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Replaced legacy palette with original LocalTune slate and deep teal Material3 color tokens and tonal surface ladder.

package dev.localtune.app.ui.theme

import androidx.compose.ui.graphics.Color

// Light tonal surface ladder and inks (cool slate / mist canvas)
val SlateCanvas = Color(0xFFF2F5F6)
val SlateSurfaceLow = Color(0xFFF8FAFB)
val SlateSurface = Color(0xFFFFFFFF)
val SlateSurfaceHigh = Color(0xFFEAF0F2)
val SlateSurfaceVariant = Color(0xFFE0E9EC)
val SlateOutline = Color(0xFFB4C5C9)
val SlateOutlineSubtle = Color(0xFFD5E0E3)
val SlateInk = Color(0xFF0D1D23)
val SlateInkSecondary = Color(0xFF425B63)
val SlateInkMuted = Color(0xFF5D767E)

// Dark tonal surface ladder and inks (deep slate / night teal)
val NightCanvas = Color(0xFF0A1216)
val NightSurfaceLow = Color(0xFF0F1B21)
val NightSurface = Color(0xFF14242C)
val NightSurfaceHigh = Color(0xFF1A2D36)
val NightSurfaceVariant = Color(0xFF213742)
val NightOutline = Color(0xFF344F5A)
val NightOutlineSubtle = Color(0xFF233842)
val NightInk = Color(0xFFE6F1F3)
val NightInkSecondary = Color(0xFFA2BAC1)
val NightInkMuted = Color(0xFF7B959D)

// LocalTune brand accents
val TealPrimary = Color(0xFF0B6B6F)
val TealPrimaryDark = Color(0xFF58C7C4)
val TealContainerLight = Color(0xFFC9EAE8)
val TealContainerDark = Color(0xFF0E4548)
val TealOnContainerLight = Color(0xFF043234)
val TealOnContainerDark = Color(0xFFB8EEEC)

val SageGreen = Color(0xFF1E7558)
val SageGreenDark = Color(0xFF68CCA8)
val SageContainerLight = Color(0xFFCDEEE1)
val SageContainerDark = Color(0xFF103E30)

val IndigoCompare = Color(0xFF4454B0)
val IndigoCompareDark = Color(0xFF9AA8F2)
val IndigoContainerLight = Color(0xFFDCE1FA)
val IndigoContainerDark = Color(0xFF242F68)

// Semantic metric series colors (light / dark tuned for WCAG AA contrast)
val LossColor = Color(0xFFB83A3A)
val LossColorDark = Color(0xFFF28B8B)
val PplColor = Color(0xFF146B8C)
val PplColorDark = Color(0xFF6BC4E5)
val LrColor = Color(0xFF1E7558)
val LrColorDark = Color(0xFF68CCA8)
val RssColor = Color(0xFF6C4599)
val RssColorDark = Color(0xFFC3A3ED)
val AmberColor = Color(0xFF9F5B0C)
val AmberColorDark = Color(0xFFF0B462)
val SlateNeutral = Color(0xFF526870)
val SlateNeutralDark = Color(0xFF9AB0B8)

// Dedicated console surface tokens (always dark slate for log legibility)
val TerminalBackground = Color(0xFF0C151A)
val TerminalHeader = Color(0xFF122027)
val TerminalBorder = Color(0xFF223640)
val TerminalMutedText = Color(0xFF8AA4AC)
