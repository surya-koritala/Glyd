- The chat page of `glyd run` and `glyd serve` draws tables, quotes, highlighted code and Mermaid flowcharts, and a finished HTML or SVG block
  has Preview: the page runs in a frame sandboxed to its scripts alone, with no network and no reach into the chat; a script error is said under
  it with Ask to fix. Its Stats show the writing speed, the GPU's load, memory, temperature and power, the CPU, the RAM and the disk live, and
  each answer says how long its first words took and its tokens a second. As Ibis's page had them; the look is unchanged.
- `GET /v1/glyd/status` answers on every server (it was 404 without `--page`), with the requests running and waiting and the tokens written a
  second; the computer's numbers are sampled only while a page reads them.
