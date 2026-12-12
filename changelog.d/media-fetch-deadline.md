- A media URL's fetch has one deadline for the whole of it, its redirects and its body with it (`--image-fetch-timeout`, 30 s): five slow redirects
  took 10.8 s of a 2 s limit before, and now end at 2 s. A request's URLs together have twice the time (60 s), where a prompt's 32 could take
  an hour and a half; at most 5 redirects are followed; and a client that disconnects stops its request's fetches.
