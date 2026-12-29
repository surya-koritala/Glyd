- On Windows, `glyd run` and `glyd serve` check before a model loads that Windows has room for it: what a model takes of the graphics card counts in Windows' memory for programs (RAM and page
  file together) as well. Where the page file has to grow, glyd gives it time to; where the room cannot be had, the load is refused in one sentence with what is missing and the fix. `glyd doctor` says
  the limit, what is free of it, and where a page file set by hand is too small for the card.
- `glyd update` and `glyd code` take a folder as Windows writes it in `GLYD_RELEASE_URL` (`C:\dir`), as `install.ps1` does. What is taken from it is checked as before.
