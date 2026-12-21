package com.bitlakelab.cavstudio.ui.theme

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.bitlakelab.cavstudio.resources.Res
import com.bitlakelab.cavstudio.resources.geist_bold
import com.bitlakelab.cavstudio.resources.geist_medium
import com.bitlakelab.cavstudio.resources.geist_mono_medium
import com.bitlakelab.cavstudio.resources.geist_mono_regular
import com.bitlakelab.cavstudio.resources.geist_regular
import com.bitlakelab.cavstudio.resources.geist_semibold
import org.jetbrains.compose.resources.Font

/** The graphite brand shared with CavChat: dark blue-black base, violet → blue → cyan accent. */
object Brand {
    val BgTop = Color(0xFF161B26)
    val BgBottom = Color(0xFF07090D)
    val Panel = Color(0xFF0F141D)
    val Surface = Color(0xFF131A26)
    val SurfaceHigh = Color(0xFF1A2232)
    val SurfaceHigher = Color(0xFF222C3F)
    val Border = Color(0xFF253044)
    val BorderStrong = Color(0xFF34415A)
    val Text = Color(0xFFE8ECF4)
    val TextDim = Color(0xFF94A0B6)
    val TextFaint = Color(0xFF5E6A80)

    val Violet = Color(0xFF6A17FC)
    val Blue = Color(0xFF1A5BFB)
    val Azure = Color(0xFF0085FB)
    val Cyan = Color(0xFF00F5FB)
    val Accent = Color(0xFF3D8BFF)

    val Good = Color(0xFF3DDC97)
    val Warn = Color(0xFFFFB547)
    val Bad = Color(0xFFFF5D6C)
    val Info = Color(0xFF4DA3FF)
    val Idle = Color(0xFF6B7690)

    val accentColors = listOf(Violet, Blue, Azure, Cyan)
    val accent: Brush get() = Brush.linearGradient(accentColors)
    val accentHorizontal: Brush get() = Brush.horizontalGradient(accentColors)
    val background: Brush get() = Brush.verticalGradient(listOf(BgTop, BgBottom))

    /** One color per node in the charts, distinct on the dark base. */
    val series = listOf(
        Color(0xFF00E1EC), Color(0xFFA47BFF), Color(0xFF4C8DFF), Color(0xFFFFB547),
        Color(0xFFFF5FA2), Color(0xFF3DDC97), Color(0xFFFF7A45), Color(0xFFC6F432),
        Color(0xFF7FDBFF), Color(0xFFE879F9),
    )

    fun seriesColor(index: Int): Color = series[((index % series.size) + series.size) % series.size]
}

private val Colors = darkColorScheme(
    primary = Brand.Accent,
    onPrimary = Color.White,
    primaryContainer = Color(0xFF16346E),
    onPrimaryContainer = Color(0xFFD8E4FF),
    secondary = Color(0xFFA47BFF),
    onSecondary = Color(0xFF1B0B3C),
    secondaryContainer = Color(0xFF2E1C5C),
    onSecondaryContainer = Color(0xFFE9DDFF),
    tertiary = Brand.Cyan,
    onTertiary = Color(0xFF00363A),
    background = Brand.BgBottom,
    onBackground = Brand.Text,
    surface = Brand.Surface,
    onSurface = Brand.Text,
    surfaceVariant = Brand.SurfaceHigh,
    onSurfaceVariant = Brand.TextDim,
    surfaceTint = Color.Transparent,
    surfaceContainerLowest = Brand.BgBottom,
    surfaceContainerLow = Brand.Panel,
    surfaceContainer = Brand.Surface,
    surfaceContainerHigh = Brand.SurfaceHigh,
    surfaceContainerHighest = Brand.SurfaceHigher,
    surfaceBright = Brand.SurfaceHigher,
    surfaceDim = Brand.BgBottom,
    outline = Brand.BorderStrong,
    outlineVariant = Brand.Border,
    inverseSurface = Brand.Text,
    inverseOnSurface = Brand.BgTop,
    inversePrimary = Brand.Blue,
    error = Brand.Bad,
    onError = Color(0xFF3A0008),
    errorContainer = Color(0xFF4A1219),
    onErrorContainer = Color(0xFFFFDADC),
    scrim = Color(0xFF000000),
)

private val Shapes = Shapes(
    extraSmall = RoundedCornerShape(4.dp),
    small = RoundedCornerShape(8.dp),
    medium = RoundedCornerShape(12.dp),
    large = RoundedCornerShape(16.dp),
    extraLarge = RoundedCornerShape(22.dp),
)

/** Monospace for codes, ids, numbers and JSON. */
val LocalMono = staticCompositionLocalOf<FontFamily> { FontFamily.Monospace }

@Composable
fun CavStudioTheme(content: @Composable () -> Unit) {
    val sans = FontFamily(
        Font(Res.font.geist_regular, FontWeight.Normal),
        Font(Res.font.geist_medium, FontWeight.Medium),
        Font(Res.font.geist_semibold, FontWeight.SemiBold),
        Font(Res.font.geist_bold, FontWeight.Bold),
    )
    val mono = FontFamily(
        Font(Res.font.geist_mono_regular, FontWeight.Normal),
        Font(Res.font.geist_mono_medium, FontWeight.Medium),
    )
    val base = Typography()
    fun TextStyle.s() = copy(fontFamily = sans)
    val typography = Typography(
        displayLarge = base.displayLarge.s(),
        displayMedium = base.displayMedium.s().copy(fontWeight = FontWeight.SemiBold, letterSpacing = (-1).sp),
        displaySmall = base.displaySmall.s().copy(fontWeight = FontWeight.SemiBold, letterSpacing = (-0.5).sp),
        headlineLarge = base.headlineLarge.s().copy(fontWeight = FontWeight.SemiBold, letterSpacing = (-0.5).sp),
        headlineMedium = base.headlineMedium.s().copy(fontWeight = FontWeight.SemiBold, letterSpacing = (-0.4).sp),
        headlineSmall = base.headlineSmall.s().copy(fontWeight = FontWeight.SemiBold, fontSize = 22.sp, letterSpacing = (-0.3).sp),
        titleLarge = base.titleLarge.s().copy(fontWeight = FontWeight.SemiBold, fontSize = 19.sp, letterSpacing = (-0.2).sp),
        titleMedium = base.titleMedium.s().copy(fontWeight = FontWeight.SemiBold, fontSize = 15.sp),
        titleSmall = base.titleSmall.s().copy(fontWeight = FontWeight.SemiBold, fontSize = 13.sp),
        bodyLarge = base.bodyLarge.s().copy(fontSize = 15.sp, lineHeight = 22.sp),
        bodyMedium = base.bodyMedium.s().copy(fontSize = 13.5.sp, lineHeight = 20.sp),
        bodySmall = base.bodySmall.s().copy(fontSize = 12.sp, lineHeight = 17.sp),
        labelLarge = base.labelLarge.s().copy(fontWeight = FontWeight.Medium, fontSize = 13.sp),
        labelMedium = base.labelMedium.s().copy(fontWeight = FontWeight.Medium, fontSize = 12.sp),
        labelSmall = base.labelSmall.s().copy(fontWeight = FontWeight.Medium, fontSize = 11.sp, letterSpacing = 0.4.sp),
    )
    androidx.compose.runtime.CompositionLocalProvider(LocalMono provides mono) {
        MaterialTheme(colorScheme = Colors, typography = typography, shapes = Shapes, content = content)
    }
}
