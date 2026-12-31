# A second test for the name check

The trained encoder passed 251 of the first 256 pairs. When we removed the correct line it substituted Harry Martinson for John M. Martinis and Sir Robert Robinson for Richard Robson, each twice. The original model returned no substitutes. The trained model failed the [registered rule](PROTOCOL.md).

We added an optional control that withholds a candidate unless the query contains one recognizable full name matching its archive entry. The original 256 pairs are now exploratory for that change. We also added an exact name and field lookup. The archive is structured, so a tiny lookup may be enough.

Before encoding any new questions, add all 101 individuals from the same API snapshot whose single prize was in Economic Sciences. None is in the first cohort. Append 202 notes to the original archive. Test the four [fixed questions](economics.py) per new person. Use the same removal procedure on the enlarged 1,990-note archive. Never refit a cutoff, projection or encoder. Test all three calibrated systems directly, with the name control and against the literal lookup. Count paired passes and unsupported returns after removal. Report the first cohort separately and keep the original release decision. The demo and default index continue to use the original 1,788 notes.

This is a test of new people, wording and a new prize field within the same source. The lookup knows the document structure and vocabulary. All questions include a full name. Independent languages, new archives and unstructured questions remain open.
