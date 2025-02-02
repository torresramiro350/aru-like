let SessionLoad = 1
let s:so_save = &g:so | let s:siso_save = &g:siso | setg so=0 siso=0 | setl so=-1 siso=-1
let v:this_session=expand("<sfile>:p")
silent only
silent tabonly
cd ~/Documents/HAWC/HAWC-analysis/aru-like
if expand('%') == '' && !&modified && line('$') <= 1 && getline(1) == ''
  let s:wipebuf = bufnr('%')
endif
let s:shortmess_save = &shortmess
if &shortmess =~ 'A'
  set shortmess=aoOA
else
  set shortmess=aoO
endif
badd +1 pyproject.toml
badd +234 aru_like/sigmaps/ts_and_sig_maps.py
badd +1 aru_like/scripts/map_smoothing.py
badd +6 ruff.toml
badd +13 aru_like/maptrees/read_dailymaps.py
badd +29 ~/Documents/HAWC-analysis/aru-like/aru_like/processing/skymap_processing.py
badd +1 README.md
badd +4 ~/Documents/HAWC/HAWC-analysis/aru-like/aru_like/logging/aru_logger.py
badd +8 ~/Documents/HAWC/HAWC-analysis/aru-like/pyrightconfig.json
badd +7 ~/Documents/HAWC/HAWC-analysis/aru-like/aru_like/typing/types_catalog.py
badd +3 aru_like/typing/__init__.py
argglobal
%argdel
set stal=2
tabnew +setlocal\ bufhidden=wipe
tabrewind
edit aru_like/sigmaps/ts_and_sig_maps.py
let s:save_splitbelow = &splitbelow
let s:save_splitright = &splitright
set splitbelow splitright
wincmd _ | wincmd |
vsplit
1wincmd h
wincmd w
let &splitbelow = s:save_splitbelow
let &splitright = s:save_splitright
wincmd t
let s:save_winminheight = &winminheight
let s:save_winminwidth = &winminwidth
set winminheight=0
set winheight=1
set winminwidth=0
set winwidth=1
exe 'vert 1resize ' . ((&columns * 107 + 107) / 215)
exe 'vert 2resize ' . ((&columns * 107 + 107) / 215)
argglobal
balt pyproject.toml
setlocal fdm=manual
setlocal fde=0
setlocal fmr={{{,}}}
setlocal fdi=#
setlocal fdl=99
setlocal fml=1
setlocal fdn=20
setlocal fen
silent! normal! zE
17,19fold
20,33fold
39,41fold
17,49fold
52,57fold
58,78fold
87,89fold
52,101fold
104,110fold
111,124fold
132,134fold
143,145fold
148,150fold
104,158fold
161,167fold
168,176fold
188,198fold
200,210fold
212,222fold
224,235fold
244,245fold
240,247fold
237,247fold
161,247fold
250,256fold
257,266fold
274,279fold
287,292fold
297,303fold
304,306fold
308,313fold
294,313fold
250,320fold
323,332fold
333,343fold
350,358fold
323,361fold
365,370fold
377,383fold
364,392fold
395,404fold
405,415fold
422,430fold
395,433fold
436,444fold
445,455fold
458,460fold
475,485fold
490,498fold
510,512fold
513,520fold
521,529fold
533,535fold
510,535fold
506,535fold
501,535fold
436,553fold
let &fdl = &fdl
let s:l = 234 - ((30 * winheight(0) + 20) / 41)
if s:l < 1 | let s:l = 1 | endif
keepjumps exe s:l
normal! zt
keepjumps 234
normal! 012|
wincmd w
argglobal
if bufexists(fnamemodify("ruff.toml", ":p")) | buffer ruff.toml | else | edit ruff.toml | endif
if &buftype ==# 'terminal'
  silent file ruff.toml
endif
balt pyproject.toml
setlocal fdm=manual
setlocal fde=0
setlocal fmr={{{,}}}
setlocal fdi=#
setlocal fdl=99
setlocal fml=1
setlocal fdn=20
setlocal fen
silent! normal! zE
7,13fold
14,18fold
let &fdl = &fdl
let s:l = 1 - ((0 * winheight(0) + 20) / 41)
if s:l < 1 | let s:l = 1 | endif
keepjumps exe s:l
normal! zt
keepjumps 1
normal! 0
wincmd w
exe 'vert 1resize ' . ((&columns * 107 + 107) / 215)
exe 'vert 2resize ' . ((&columns * 107 + 107) / 215)
tabnext
edit aru_like/sigmaps/ts_and_sig_maps.py
let s:save_splitbelow = &splitbelow
let s:save_splitright = &splitright
set splitbelow splitright
wincmd _ | wincmd |
vsplit
1wincmd h
wincmd w
let &splitbelow = s:save_splitbelow
let &splitright = s:save_splitright
wincmd t
let s:save_winminheight = &winminheight
let s:save_winminwidth = &winminwidth
set winminheight=0
set winheight=1
set winminwidth=0
set winwidth=1
exe 'vert 1resize ' . ((&columns * 107 + 107) / 215)
exe 'vert 2resize ' . ((&columns * 107 + 107) / 215)
argglobal
balt ~/Documents/HAWC/HAWC-analysis/aru-like/pyrightconfig.json
setlocal fdm=manual
setlocal fde=0
setlocal fmr={{{,}}}
setlocal fdi=#
setlocal fdl=99
setlocal fml=1
setlocal fdn=20
setlocal fen
silent! normal! zE
17,19fold
20,33fold
39,41fold
17,49fold
52,57fold
58,78fold
87,89fold
52,101fold
104,110fold
111,124fold
132,134fold
143,145fold
148,150fold
104,158fold
161,167fold
168,176fold
188,198fold
200,210fold
212,222fold
224,235fold
244,245fold
240,247fold
237,247fold
161,247fold
250,256fold
257,266fold
274,279fold
287,292fold
297,303fold
304,306fold
308,313fold
294,313fold
250,320fold
323,332fold
333,343fold
350,358fold
323,361fold
365,370fold
377,383fold
364,392fold
395,404fold
405,415fold
422,430fold
395,433fold
436,444fold
445,455fold
458,460fold
475,485fold
490,498fold
510,512fold
513,520fold
521,529fold
533,535fold
510,535fold
506,535fold
501,535fold
436,553fold
let &fdl = &fdl
let s:l = 5 - ((4 * winheight(0) + 20) / 41)
if s:l < 1 | let s:l = 1 | endif
keepjumps exe s:l
normal! zt
keepjumps 5
normal! 0
wincmd w
argglobal
if bufexists(fnamemodify("aru_like/typing/__init__.py", ":p")) | buffer aru_like/typing/__init__.py | else | edit aru_like/typing/__init__.py | endif
if &buftype ==# 'terminal'
  silent file aru_like/typing/__init__.py
endif
balt ~/Documents/HAWC/HAWC-analysis/aru-like/aru_like/typing/types_catalog.py
setlocal fdm=manual
setlocal fde=0
setlocal fmr={{{,}}}
setlocal fdi=#
setlocal fdl=99
setlocal fml=1
setlocal fdn=20
setlocal fen
silent! normal! zE
1,11fold
let &fdl = &fdl
let s:l = 3 - ((2 * winheight(0) + 20) / 41)
if s:l < 1 | let s:l = 1 | endif
keepjumps exe s:l
normal! zt
keepjumps 3
normal! 0
wincmd w
2wincmd w
exe 'vert 1resize ' . ((&columns * 107 + 107) / 215)
exe 'vert 2resize ' . ((&columns * 107 + 107) / 215)
tabnext 2
set stal=1
if exists('s:wipebuf') && len(win_findbuf(s:wipebuf)) == 0 && getbufvar(s:wipebuf, '&buftype') isnot# 'terminal'
  silent exe 'bwipe ' . s:wipebuf
endif
unlet! s:wipebuf
set winheight=1 winwidth=20
let &shortmess = s:shortmess_save
let &winminheight = s:save_winminheight
let &winminwidth = s:save_winminwidth
let s:sx = expand("<sfile>:p:r")."x.vim"
if filereadable(s:sx)
  exe "source " . fnameescape(s:sx)
endif
let &g:so = s:so_save | let &g:siso = s:siso_save
set hlsearch
nohlsearch
doautoall SessionLoadPost
unlet SessionLoad
" vim: set ft=vim :
