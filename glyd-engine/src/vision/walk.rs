//! The places of a prompt's pages (`kinds::ImagePositions::Pages`, Unlimited OCR's second release's: vLLM's `page_coordinates`): each image a page of the
//! prompt behind a marker of its own (`<PAGE><image>`), and each of the reply's markers the next page read. A token's row of the positions the kernels turn
//! by and route by (`dynamic::images`): its place within its page and the page, which the rotary's two axes turn by (`kinds::Dash`, PAGES), and the
//! image tokens of the page a query reads its blocks of. A reply's tokens are told as they are run (`Walk::told`): a marker among them turns the page.

use crate::ffi::{err, Result};

/// A sequence's pages: the prompt's, up to its last image's last token, and the reply's after it (what follows the last image in the prompt is the reply's
/// here, as its readers have it).
///  - The page of a token is the markers up to and with it: page 0 before the first; after the last image the markers count from 0 again, and past the
///    prompt's pages the last one's.
///  - Its place within its page: the tokens of the page before it, the prompt's up to its last image and the reply's (a page is one run of each: the reply's
///    goes on where the prompt's ended, by its count); a marker past the last page begins there again. So a token's place is at most its position.
///  - The page it reads the blocks of: the marker's it follows, one of the prompt's; none before a marker and past the pages.
#[derive(Clone, Debug)]
pub struct Walk {
    marker: u32,
    modulo: i32,
    /// The tokens of the prompt, the place of its last image token, and its pages.
    prompt: usize,
    last: usize,
    pages: i32,
    /// The prompt's tokens of each page (page 0 before the first marker), up to the last image's last.
    counts: Vec<i32>,
    /// Each page's image tokens: the first and the one after the last.
    spans: Vec<[i32; 2]>,
    /// Each token's walk so far and its row.
    at: Vec<Place>,
    rows: Vec<[i32; 6]>,
}

/// The walk up to a token: the markers, its page, the page's first token here and the reply's last marker.
#[derive(Clone, Copy, Debug, Default)]
struct Place {
    marks: i32,
    page: i32,
    run: i32,
    mark: i32,
}

/// The refusal of a prompt whose images are not each a page.
const EACH_PAGE: &str = "this model reads each image as a page: a <PAGE> marker right before every image of the prompt, and none without one";

impl Walk {
    /// `prompt`'s, its images' tokens `image` each a run as long as its rows; the page a rotary turns by is taken modulo `modulo` (0: as it is).
    pub fn new(prompt: &[u32], image: u32, marker: u32, modulo: usize) -> Result<Walk> {
        let starts: Vec<usize> = (0..prompt.len()).filter(|&i| prompt[i] == image && (i == 0 || prompt[i - 1] != image)).collect();
        let spans: Vec<[i32; 2]> = starts.iter().map(|&at| [at as i32, (at + prompt[at..].iter().take_while(|&&t| t == image).count()) as i32]).collect();
        let Some(&[_, end]) = spans.last() else { return err(EACH_PAGE) };
        let last = end as usize - 1;
        let marks = prompt[..last].iter().filter(|&&t| t == marker).count();
        if marks != starts.len() || starts.iter().any(|&at| at == 0 || prompt[at - 1] != marker) {
            return err(EACH_PAGE);
        }
        let mut counts = vec![0i32; spans.len() + 1];
        let mut page = 0;
        for &t in &prompt[..=last] {
            page += usize::from(t == marker);
            counts[page] += 1;
        }
        let (n, modulo) = (prompt.len(), i32::try_from(modulo).unwrap_or(0));
        let mut w = Walk { marker, modulo, prompt: n, last, pages: spans.len() as i32, counts, spans, at: Vec::with_capacity(n), rows: Vec::with_capacity(n) };
        prompt.iter().for_each(|&t| w.push(t));
        Ok(w)
    }

    /// The next token.
    fn push(&mut self, t: u32) {
        let (i, before) = (self.rows.len(), self.at.last().copied());
        let (p, turns, input) = (before.unwrap_or_default(), t == self.marker, i <= self.last);
        let marks = p.marks + i32::from(turns);
        let since = if input { marks } else { marks - self.pages };
        let page = since.min(self.pages);
        let i = i as i32;
        // (the reply's run of a page is its own, also where it begins with the marker of the page the last image is)
        let run = if before.is_none_or(|b| b.page != page) || i == self.last as i32 + 1 { i } else { p.run };
        let mark = if turns && !input { i } else { p.mark };
        let held = self.counts[page as usize];
        let place = match (since > self.pages, input) {
            (true, _) => held + i - mark,
            (false, true) => i - run,
            (false, false) => held + i - run,
        };
        let read = usize::try_from(since - 1).ok().and_then(|k| self.spans.get(k)).copied().unwrap_or([0, 0]);
        self.at.push(Place { marks, page, run, mark });
        self.rows.push([place, if self.modulo > 0 { page % self.modulo } else { page }, 0, read[0], read[1], 0]);
    }

    /// `tokens` run from position `at` on: the prompt's are known, the reply's join the walk, in the place of any told there before (drafts gone back in).
    pub fn told(&mut self, at: usize, tokens: &[u32]) -> Result<()> {
        let prompt = self.prompt;
        for (p, &t) in (at..).zip(tokens).filter(|(p, _)| *p >= prompt) {
            if p > self.rows.len() {
                return err(format!("a token at {p} of a sequence of pages whose tokens are told up to {}", self.rows.len()));
            }
            self.at.truncate(p);
            self.rows.truncate(p);
            self.push(t);
        }
        Ok(())
    }

    /// The row of the token at `p`: [its place within its page, the page (modulo), 0, the first and the one after the last image token of the page it reads
    /// the blocks of (0, 0: every block's), 0]. None: a token not told.
    pub fn row(&self, p: usize) -> Option<[i32; 6]> {
        self.rows.get(p).copied()
    }

    /// The row of the token at `p` of a sequence with no image: page 0, its place its position, every block read.
    pub fn text(p: usize) -> [i32; 6] {
        [p as i32, 0, 0, 0, 0, 0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMAGE: u32 = 1;
    const PAGE: u32 = 2;

    /// The walk's columns of a prompt of roles (0 text, 1 an image's token, 2 a marker) and the reply told after it a token at a time.
    fn walk(prompt: &[u32], reply: &[u32]) -> [Vec<i32>; 3] {
        let mut w = Walk::new(prompt, IMAGE, PAGE, 0).unwrap_or_else(|e| panic!("{}", e.msg));
        for (i, t) in reply.iter().enumerate() {
            w.told(prompt.len() + i, &[*t]).unwrap();
        }
        let rows: Vec<[i32; 6]> = (0..prompt.len() + reply.len()).map(|p| w.row(p).unwrap()).collect();
        assert!(w.row(rows.len()).is_none() && rows.iter().all(|r| (r[2], r[5]) == (0, 0)));
        // (the page read, by its image tokens: -1 none)
        let read = rows.iter().map(|r| w.spans.iter().position(|s| *s == [r[3], r[4]]).map_or(-1, |k| k as i32)).collect();
        [rows.iter().map(|r| r[0]).collect(), rows.iter().map(|r| r[1]).collect(), read]
    }

    /// The coordinates vLLM's own tests hold its `page_coordinates` to: two pages and a reply that turns both; a reply that turns past the last page,
    /// whose places begin again where the prompt's of it ended and which reads every block (there is no image of the page it would read).
    #[test]
    fn the_pages_are_the_readers() {
        let [place, page, read] = walk(&[0, 2, 1, 1, 2, 1, 1, 1, 0], &[2, 0, 0, 2, 0]);
        assert_eq!(page, [0, 1, 1, 1, 2, 2, 2, 2, 0, 1, 1, 1, 2, 2]);
        assert_eq!(place, [0, 0, 1, 2, 0, 1, 2, 3, 1, 3, 4, 5, 4, 5]);
        assert_eq!(read, [-1, 0, 0, 0, 1, 1, 1, 1, -1, 0, 0, 0, 1, 1]);
        let [place, page, read] = walk(&[0, 2, 1, 1, 0], &[2, 0, 2, 0]);
        assert_eq!(page, [0, 1, 1, 1, 0, 1, 1, 1, 1]);
        assert_eq!(place, [0, 0, 1, 2, 1, 3, 4, 3, 4]);
        assert_eq!(read, [-1, 0, 0, 0, -1, 0, 0, -1, -1]);
    }

    /// A reply that begins with a marker right behind the one image goes on in the image's page by its count, as the release's own code has it, both of the
    /// whole sequence and of a token at a time (vLLM's of a whole sequence counts the prompt's run twice there), and no token's place is past its position.
    #[test]
    fn a_marker_right_behind_the_image_goes_on_in_its_page() {
        let [place, page, read] = walk(&[0, 2, 1, 1], &[2, 0, 0, 2, 0]);
        assert_eq!(page, [0, 1, 1, 1, 1, 1, 1, 1, 1]);
        assert_eq!(place, [0, 0, 1, 2, 3, 4, 5, 3, 4]);
        assert_eq!(read, [-1, 0, 0, 0, 0, 0, 0, -1, -1]);
        assert!(place.iter().enumerate().all(|(i, &p)| p as usize <= i));
    }

    /// Drafts gone back in are told over; a token past those told is refused; the page a rotary turns by is folded; and a prompt whose images are not each
    /// behind a marker, or with a marker and no image, is refused in words.
    #[test]
    fn a_reply_is_told_again_and_a_prompt_without_its_markers_refused() {
        let prompt = [0, 2, 1, 1, 2, 1, 0];
        let mut w = Walk::new(&prompt, IMAGE, PAGE, 2).unwrap();
        assert_eq!((w.row(4).unwrap(), w.row(1).unwrap()), ([0, 0, 0, 5, 6, 0], [0, 1, 0, 2, 4, 0]));
        w.told(5, &[1, 0, 2, 0, 2]).unwrap();
        let drafted = w.row(8).unwrap();
        w.told(8, &[2]).unwrap();
        assert!(w.row(8).unwrap() != drafted && w.row(9).is_none());
        assert!(w.told(10, &[0]).unwrap_err().msg.contains("told up to 9"));
        for bad in [&[0, 1, 1][..], &[2, 0, 1], &[2, 1, 2, 0, 1], &[2, 2, 1], &[0, 0], &[1]] {
            assert!(Walk::new(bad, IMAGE, PAGE, 2).unwrap_err().msg.contains("<PAGE> marker"), "{bad:?}");
        }
        assert_eq!(Walk::text(7), [7, 0, 0, 0, 0, 0]);
    }
}
