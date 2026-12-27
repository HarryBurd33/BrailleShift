"""Synthetic binary STL checks without the iCub download."""

from struct import pack
import unittest

from verification.audit_icub import check_design


def mesh(*tips):
    # One triangle per tip, with the other two vertices on the flat plate.
    return (
        bytes(80)
        + pack("<I", len(tips))
        + b"".join(pack("<12fH", 0, 1, 0, -1, 5, 0, *tip, 1, 5, 0, 0) for tip in tips)
    )


class DesignTests(unittest.TestCase):
    def test_w_and_blank(self):
        w = mesh((0, 6.5, 2), (-4, 6.5, -2), (0, 6.5, -2), (4.0001, 6.5, -2))
        check_design("W", w)
        check_design("Space", mesh((0, 5, 2)))
        with self.assertRaisesRegex(ValueError, "Space: CAD dots '2456'"):
            check_design("Space", w)
        with self.assertRaisesRegex(ValueError, "V: CAD dots '2456'.*'1236'"):
            check_design("V", w)

    def test_malformed_triangle_and_off_grid_apex(self):
        stl = mesh((-4.01, 6.5, 2))
        with self.assertRaisesRegex(ValueError, "outside"):
            check_design("A", stl)
        with self.assertRaisesRegex(ValueError, "length"):
            check_design("A", stl[:-1])
