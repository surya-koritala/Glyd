- Decoding with 9 to 16 users at once is faster on Ada GPUs: a product of a few rows by a matrix with fewer 64-row blocks than the GPU has processors now asks for its next words ahead of time, or splits each block in two. With 8 users or
  fewer it is as fast as before, and the replies are the same to the bit.
