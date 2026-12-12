"""Fast exact shortest-path solver for a batch of grid mazes.

Each maze is packed into one Python integer, one bit per cell (the
newline at the end of each row becomes a wall bit, which also stops
horizontal steps from wrapping between rows).  A breadth-first search
then expands a whole frontier at a time with four big-integer shifts:

    frontier = ((f << 1) | (f >> 1) | (f << W) | (f >> W)) & unvisited

so the per-level work runs in C instead of a Python loop over cells.
The bit order is chosen so the start cell sits at the low end of the
integer, keeping the frontier integers as short as possible while the
search is still local.  Levels are unrolled four at a time; the exit
can only be reached on a level whose parity matches the Manhattan
distance, so only two of the four frontiers need checking per block.

One shape defeats frontier expansion: a long corridor, where the
frontier stays tiny for thousands of levels.  After 128 levels the
solver estimates the remaining cost of both methods from how many new
cells each level has been finding; if a plain per-cell BFS looks
clearly cheaper it converts the unvisited mask to a bytearray and
finishes with that instead.
"""

import os

# Grid bytes -> '1' for open cells, '0' for walls and row newlines,
# ready for int(..., 2) to pack into a bit mask.
_BITS = bytes.maketrans(b".SE#\n", b"11100")
# Binary-string characters -> visited flags (unvisited open = 0).
_VIS = bytes.maketrans(b"01", b"\x01\x00")


def _cell_bfs(vis, queue, exit_at, width, dist):
    """Per-cell BFS continuation.

    ``queue`` holds the frontier cells at distance ``dist`` in a
    padded grid (one wall row above and below, newline wall bits at
    each row end), ``vis`` marks walls and already-visited cells.
    """
    head = 0
    append = queue.append
    while head < len(queue):
        dist += 1
        end = len(queue)
        while head < end:
            p = queue[head]
            head += 1
            n = p - 1
            if not vis[n]:
                if n == exit_at:
                    return dist
                vis[n] = 1
                append(n)
            n = p + 1
            if not vis[n]:
                if n == exit_at:
                    return dist
                vis[n] = 1
                append(n)
            n = p - width
            if not vis[n]:
                if n == exit_at:
                    return dist
                vis[n] = 1
                append(n)
            n = p + width
            if not vis[n]:
                if n == exit_at:
                    return dist
                vis[n] = 1
                append(n)
    return -1


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = ""
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(in_dir + "/" + name, "rb") as fh:
        data = fh.read()

    index = data.index
    nl = index(10)
    total = int(data[:nl])
    pos = nl + 1
    answers = []
    append = answers.append

    for _ in range(total):
        sp = index(32, pos)
        nl = index(10, sp)
        rows = int(data[pos:sp])
        cols = int(data[sp + 1:nl])
        pos = nl + 1
        width = cols + 1  # row length in the file, newline included
        size = rows * width
        grid = data[pos:pos + size]
        pos += size
        start = grid.find(83)  # 'S'
        exit_at = grid.find(69)  # 'E'

        # Pack the maze into a bit mask, start cell at the low end.
        if start * 2 <= size:
            mask = int(grid.translate(_BITS)[::-1], 2)
            frontier = 1 << start
            target = 1 << exit_at
            forward = True
        else:
            mask = int(grid.translate(_BITS), 2)
            frontier = 1 << (size - 1 - start)
            target = 1 << (size - 1 - exit_at)
            forward = False
        unvisited = mask ^ frontier

        sr, sc = divmod(start, width)
        er, ec = divmod(exit_at, width)
        manhattan = abs(sr - er) + abs(sc - ec)
        if manhattan == 1:
            # Start and exit are neighbours, so no search is needed.
            append("1")
            continue
        odd = manhattan & 1

        dist = 0
        answer = -1
        while True:
            frontier = ((frontier << 1) | (frontier >> 1)
                        | (frontier << width) | (frontier >> width)) & unvisited
            unvisited ^= frontier
            f1 = frontier
            frontier = ((frontier << 1) | (frontier >> 1)
                        | (frontier << width) | (frontier >> width)) & unvisited
            unvisited ^= frontier
            f2 = frontier
            frontier = ((frontier << 1) | (frontier >> 1)
                        | (frontier << width) | (frontier >> width)) & unvisited
            unvisited ^= frontier
            f3 = frontier
            frontier = ((frontier << 1) | (frontier >> 1)
                        | (frontier << width) | (frontier >> width)) & unvisited
            unvisited ^= frontier
            dist += 4

            if dist >= manhattan:
                if odd:
                    if (f1 | f3) & target:
                        answer = dist - 3 if f1 & target else dist - 1
                        break
                elif (f2 | frontier) & target:
                    answer = dist - 2 if f2 & target else dist
                    break
            if not frontier:
                break

            if dist == 128 and size > 6000:
                remaining = unvisited.bit_count()
                visited = mask.bit_count() - remaining
                # Switch to per-cell BFS when levels are finding so
                # few new cells that expanding frontiers costs more
                # than visiting the remaining cells one by one.
                if remaining > 4000 and visited * 10400 < 384000 + 192 * size:
                    bits = format(unvisited, f"0{size}b").encode()
                    if forward:
                        bits = bits[::-1]
                    vis = bytearray(b"\x01" * width
                                    + bits.translate(_VIS)
                                    + b"\x01" * width)
                    queue = []
                    rest = frontier
                    while rest:
                        low = rest & -rest
                        at = low.bit_length() - 1
                        if not forward:
                            at = size - 1 - at
                        queue.append(at + width)
                        rest ^= low
                    answer = _cell_bfs(vis, queue, exit_at + width,
                                       width, dist)
                    break

        append(str(answer))

    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(out_dir + "/" + out_name, "wb") as fh:
        fh.write(("\n".join(answers) + "\n").encode())


if __name__ == "__main__":
    main()
