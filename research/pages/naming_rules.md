# Lettering a series of shapes (the community's rule, 2026-12-02)

For a symmetry with many shapes of one kind (oxitic, kicontic, ixoic, ...), a series that reads alike (one stem and set
of modifiers) is lettered Alpha, Beta, Gamma, ... in this order, not in the order a computer lists them:

1. by the number of faces of the dualcell (the edges at a vertex): usually a good proxy for the cell counts, since the
   large shapes share their main cells and differ in how many tetrahedra fill the gaps;
2. then by the largest order of edge (a 12-faced dualcell with a decagonic edge comes after one whose largest edge is
   octagonic);
3. then by the next highest, or by how many edges have the highest, to break ties;
4. shapes with the same structure are consecutive, in any order for now.

It is more consistent than the computer's order, but a newly found shape can move the letters after it. Groups with
only a few shapes (iodecaic) keep their names (Small / Medial / Great follows this order there anyway). Greek letters
are used only for more than three shapes in a series.

The oxitic names now follow the community's agreed list (pages/oxitic_list.txt, matched by pages/oxitic_match.py),
which was lettered this way; pages/oxitic_suggest.py's suggestions are superseded by it.
