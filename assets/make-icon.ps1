# Genera el icono: icon.ico, icon.res (para el .exe), icon.rgba (ventana, 64x64) e icon.png.
Add-Type -AssemblyName System.Drawing
$dir = $PSScriptRoot

function New-Icon([int]$size) {
    $bitmap = New-Object Drawing.Bitmap $size, $size
    $g = [Drawing.Graphics]::FromImage($bitmap)
    $g.SmoothingMode = 'AntiAlias'
    $g.ScaleTransform($size / 256.0, $size / 256.0)

    # Cuadrado redondeado. Colores de https://codigominimo.github.io/.
    $square = New-Object Drawing.Drawing2D.GraphicsPath
    foreach ($c in @(@(8, 8, 180), @(136, 8, 270), @(136, 136, 0), @(8, 136, 90))) {
        $square.AddArc($c[0], $c[1], 112, 112, $c[2], 90)
    }
    $square.CloseFigure()
    $g.FillPath((New-Object Drawing.SolidBrush ([Drawing.Color]::FromArgb(0x11, 0x18, 0x20))), $square)
    # El borde lo separa de una barra de tareas oscura.
    $g.DrawPath((New-Object Drawing.Pen ([Drawing.Color]::FromArgb(0x34, 0x41, 0x4B)), 8), $square)

    # Una «N» de trazo redondo.
    $pen = New-Object Drawing.Pen ([Drawing.Color]::FromArgb(0xF3, 0xF4, 0xF0)), 30
    $pen.StartCap = 'Round'; $pen.EndCap = 'Round'; $pen.LineJoin = 'Round'
    $g.DrawLines($pen, [Drawing.Point[]]@(
        (New-Object Drawing.Point 72, 188), (New-Object Drawing.Point 72, 76),
        (New-Object Drawing.Point 168, 188), (New-Object Drawing.Point 168, 132)))

    # Destello sobre el último trazo.
    $spark = [Drawing.PointF[]]@(
        @(178, 38), @(187, 63), @(212, 72), @(187, 81), @(178, 106), @(169, 81), @(144, 72), @(169, 63) |
            ForEach-Object { New-Object Drawing.PointF $_[0], $_[1] })
    $g.FillPolygon((New-Object Drawing.SolidBrush ([Drawing.Color]::FromArgb(0x9B, 0xD6, 0x6C))), $spark)
    $g.Dispose()
    $bitmap
}

$sizes = 16, 24, 32, 48, 64, 128, 256
$images = foreach ($size in $sizes) {
    $stream = New-Object IO.MemoryStream
    (New-Icon $size).Save($stream, [Drawing.Imaging.ImageFormat]::Png)
    , $stream.ToArray()
}
[IO.File]::WriteAllBytes("$dir\icon.png", $images[-1])

# Directorio de iconos: el de un .ico apunta a posiciones; el del recurso, a identificadores.
function Get-Directory([bool]$resource) {
    $out = New-Object IO.MemoryStream
    $w = New-Object IO.BinaryWriter $out
    $w.Write([uint16]0); $w.Write([uint16]1); $w.Write([uint16]$sizes.Count)
    $offset = 6 + 16 * $sizes.Count
    for ($i = 0; $i -lt $sizes.Count; $i++) {
        $w.Write([byte]($sizes[$i] % 256)); $w.Write([byte]($sizes[$i] % 256))
        $w.Write([byte]0); $w.Write([byte]0); $w.Write([uint16]1); $w.Write([uint16]32)
        $w.Write([uint32]$images[$i].Length)
        if ($resource) { $w.Write([uint16]($i + 1)) } else { $w.Write([uint32]$offset); $offset += $images[$i].Length }
    }
    , $out.ToArray()
}

$ico = New-Object IO.MemoryStream
$bytes = Get-Directory $false
$ico.Write($bytes, 0, $bytes.Length)
foreach ($image in $images) { $ico.Write($image, 0, $image.Length) }
[IO.File]::WriteAllBytes("$dir\icon.ico", $ico.ToArray())

# Archivo .res, que el enlazador de MSVC admite directamente (sin rc.exe ni dependencias).
$res = New-Object IO.MemoryStream
$w = New-Object IO.BinaryWriter $res
function Add-Resource([int]$type, [int]$id, [byte[]]$data) {
    $w.Write([uint32]$data.Length); $w.Write([uint32]32)
    $w.Write([uint16]0xFFFF); $w.Write([uint16]$type); $w.Write([uint16]0xFFFF); $w.Write([uint16]$id)
    $w.Write([uint32]0); $w.Write([uint16]$(if ($type) { 0x1030 } else { 0 })); $w.Write([uint16]$(if ($type) { 0x409 } else { 0 }))
    $w.Write([uint32]0); $w.Write([uint32]0)
    if ($data.Length) { $w.Write($data) }
    while ($res.Length % 4) { $w.Write([byte]0) }
}
Add-Resource 0 0 @()
for ($i = 0; $i -lt $sizes.Count; $i++) { Add-Resource 3 ($i + 1) $images[$i] }
Add-Resource 14 1 (Get-Directory $true)
[IO.File]::WriteAllBytes("$dir\icon.res", $res.ToArray())

$window = New-Icon 64
$rgba = New-Object byte[] (64 * 64 * 4)
for ($y = 0; $y -lt 64; $y++) {
    for ($x = 0; $x -lt 64; $x++) {
        $p = $window.GetPixel($x, $y); $i = ($y * 64 + $x) * 4
        $rgba[$i] = $p.R; $rgba[$i + 1] = $p.G; $rgba[$i + 2] = $p.B; $rgba[$i + 3] = $p.A
    }
}
[IO.File]::WriteAllBytes("$dir\icon.rgba", $rgba)
