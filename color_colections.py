import numpy as np

colors_48 = np.array([
    # Tier 1
    [255,   0,   0],  # Red
    [255, 127,   0],  # Orange
    [255, 255,   0],  # Yellow
    [  0, 255,   0],  # Green
    [  0, 255, 255],  # Cyan
    [  0,   0, 255],  # Blue
    [128,   0, 128],  # Purple
    [255,   0, 255],  # Magenta
    [255, 255, 255],  # White
    [128, 128, 128],  # Gray
    [  0,   0,   0],  # Black
    [139,  69,  19],  # Brown

    # Tier 2
    [128,   0,   0],  # DarkRed
    [255, 128, 128],  # LightRed
    [180,  90,   0],  # DarkOrange
    [255, 190, 120],  # LightOrange
    [180, 180,   0],  # DarkYellow
    [255, 255, 160],  # LightYellow
    [  0, 128,   0],  # DarkGreen
    [144, 238, 144],  # LightGreen
    [  0, 128, 128],  # DarkCyan
    [180, 255, 255],  # LightCyan
    [  0,   0, 128],  # DarkBlue
    [128, 180, 255],  # LightBlue

    # Tier 3
    [ 64,   0, 128],  # DarkPurple
    [200, 160, 255],  # LightPurple
    [128,   0, 128],  # DarkMagenta
    [255, 160, 255],  # LightMagenta
    [192, 192, 192],  # LightGray
    [ 64,  64,  64],  # DarkGray
    [255, 220, 180],  # SkinLight
    [224, 172, 128],  # Skin
    [160, 100,  64],  # SkinDark
    [ 90,  50,  20],  # DarkBrown
    [190, 140,  90],  # LightBrown
    [255, 253, 208],  # Cream

    # Tier 4
    [255,  64,   0],  # RedOrange
    [255, 190,   0],  # YellowOrange
    [154, 205,  50],  # YellowGreen
    [  0, 200, 150],  # GreenCyan
    [  0, 128, 255],  # BlueCyan
    [ 75,   0, 130],  # BluePurple
    [180,   0, 200],  # PurpleMagenta
    [255, 182, 193],  # Pink
    [  0, 128, 128],  # Teal
    [128, 128,   0],  # Olive
    [  0,   0,  80],  # Navy
    [128,   0,  32],  # Maroon
], dtype=np.uint8)

pixel_art_colors = np.array([
    [  0,   0,   0],  # Black      #000000
    [ 29,  43,  83],  # DarkBlue   #1D2B53
    [126,  37,  83],  # DarkPurple #7E2553
    [  0, 135,  81],  # DarkGreen  #008751
    [171,  82,  54],  # Brown      #AB5236
    [ 95,  87,  79],  # DarkGray   #5F574F
    [194, 195, 199],  # LightGray  #C2C3C7
    [255, 241, 232],  # White      #FFF1E8
    [255,   0,  77],  # Red        #FF004D
    [255, 163,   0],  # Orange     #FFA300
    [255, 236,  39],  # Yellow     #FFEC27
    [  0, 228,  54],  # Green      #00E436
    [ 41, 173, 255],  # Cyan       #29ADFF
    [131, 118, 156],  # Indigo     #83769C
    [255, 119, 168],  # Pink       #FF77A8
    [255, 204, 170],  # Peach      #FFCCAA
], dtype=np.uint8)