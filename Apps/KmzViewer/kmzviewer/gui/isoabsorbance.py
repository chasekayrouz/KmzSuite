"""Time-linked DAD raster and its inset color scale."""
import weakref

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, qRgb
from PySide6.QtWidgets import QApplication, QGraphicsObject

from kmzcore.theme import INK, MUTED, PAPER
from kmzviewer.isoabsorbance import (cell_edges, color_ramp, format_limits, nearest_cell, overlapping_cells,
                                     physical_rows, reduce_rows)


def indexed_image(indices):
    return pg.functions.ndarray_to_qimage(np.ascontiguousarray(indices), QImage.Format.Format_Indexed8)


class MapWalkLine(pg.InfiniteLine):
    """Walk line with a paper casing, so it stays visible inside dark peaks."""
    def __init__(self, **kwargs):
        # The line is not movable, so its hover pen is never shown; it carries the casing,
        # which also makes InfiniteLine reserve the casing's width in its bounds.
        super().__init__(hoverPen=pg.mkPen(PAPER, width=3.6), **kwargs)

    def paint(self, painter, *args):
        left, right = self._endPoints
        painter.setPen(self.hoverPen)
        painter.drawLine(QPointF(left, 0), QPointF(right, 0))
        super().paint(painter, *args)


class ColorBar(QGraphicsObject):
    def __init__(self, view, title):
        super().__init__(view)
        self.title = title
        self.font = QFont(QApplication.font())
        self.font.setPointSize(9)
        self.metrics = QFontMetricsF(self.font)
        self.ramp = indexed_image(np.arange(256, dtype=np.uint8)[None, :])
        self.paper = QColor(PAPER)
        self.paper.setAlpha(224)
        self.labels = ('', '')
        self.rect = QRectF()
        self.available = False
        self.setZValue(30)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        view.sigResized.connect(self.relayout)

    def show_scale(self, levels, available):
        labels = format_limits(levels) if levels is not None else self.labels
        if (labels, available) == (self.labels, self.available):
            return
        self.available = available
        if labels != self.labels:
            self.prepareGeometryChange()
            self.labels = low, high = labels
            width = self.metrics.horizontalAdvance(low) + self.metrics.horizontalAdvance(high + ' mAU')
            self.rect = QRectF(0, 0, width + 136, self.metrics.height() + 2)
            self.setToolTip(f'Colors span {low} to {high} mAU; values outside use the end colors. '
                            'With Autoscale Y on, the range is the central 99% of the absorbance values in view '
                            '(across all maps when Match Y axes is on); with it off, the range stays fixed. '
                            'Hover the map for exact values.')
            self.update()
        self.relayout()

    def relayout(self):
        view = self.parentItem()
        self.setPos(view.width() - self.rect.width() - 5, 3)
        fits = view.width() >= self.rect.width() + 35 and view.height() >= self.metrics.height() + 6
        self.setVisible(self.available and fits)
        self.title.reserved_width = self.rect.width() + 5 if self.isVisible() else 0
        self.title._relayout()

    def boundingRect(self):
        return self.rect

    def paint(self, painter, *args):
        low, high = self.labels
        bar = QRectF(self.metrics.horizontalAdvance(low) + 7, (self.rect.height() - 8) / 2, 120, 8)
        painter.fillRect(self.rect, self.paper)
        painter.drawImage(bar, self.ramp)
        painter.setPen(pg.mkPen(MUTED, width=1))
        painter.drawRect(bar)
        painter.setFont(self.font)
        painter.setPen(QColor(INK))
        baseline = 1 + self.metrics.ascent()
        painter.drawText(QPointF(2, baseline), low)
        painter.drawText(QPointF(bar.right() + 5, baseline), high + ' mAU')


class AbsorbanceItem(pg.GraphicsObject):
    def __init__(self, rt, grid, view, title, color):
        super().__init__()
        self.rt, self.grid = rt, grid
        self.time_edges = cell_edges(rt)
        self.wave_edges = cell_edges(grid.wavelength_nm)
        x, y = self.time_edges, self.wave_edges
        self.extent = QRectF(x[0], y[0], x[-1] - x[0], y[-1] - y[0])
        self.time_deviation = np.abs(x - np.linspace(x[0], x[-1], x.size)).max()
        self.bar = ColorBar(view, title)
        self.horizontal = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen("#8a9099", width=1))
        self.horizontal.setZValue(11)
        self.horizontal.hide()
        self.levels = None
        self.image = None
        self._rows_key = self._drawn_levels = None
        self.color = None
        self.set_color(color)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

    def boundingRect(self):
        return self.extent

    def set_color(self, color):
        if self.color == color:
            return
        self.color = color
        self.palette = [qRgb(int(r), int(g), int(b)) for r, g, b in color_ramp(color)]
        self.bar.ramp.setColorTable(self.palette)
        self.bar.update()
        if self.image is not None:
            self.image.setColorTable(self.palette)
            self.update()

    def cell(self, point):
        i = nearest_cell(self.time_edges, point.x())
        j = nearest_cell(self.wave_edges, point.y())
        return None if i is None or j is None else (i, j)

    def window(self, x, y):
        i, k = overlapping_cells(self.time_edges, x)
        j, l = overlapping_cells(self.wave_edges, y)
        # A frozen pooled fit may outlive one of its contributing traces.
        return (weakref.ref(self.grid), i, k, j, l), self.grid.absorbance_mau[i:k, j:l]

    def set_scale(self, levels, available):
        if levels is not None and levels != self.levels:
            self.levels = levels
            self.update()
        self.bar.show_scale(self.levels, available and self.levels is not None)

    def _reduce(self, start, step, rows):
        edges = np.clip(start + step * np.arange(rows + 1), self.wave_edges[0], self.wave_edges[-1])
        return np.ascontiguousarray(reduce_rows(self.grid.absorbance_mau, self.wave_edges, edges).T, np.float32)

    def _raster(self):
        lo, hi = self.levels
        image = indexed_image(np.clip((self._means - lo) * (255 / (hi - lo)), 0, 255).round().astype(np.uint8))
        image.setColorTable(self.palette)
        return image

    def paint(self, painter, *args):
        if self.levels is None:
            return
        view = self.getViewBox()
        x, y = view.viewRange()
        lo, hi = max(y[0], self.wave_edges[0]), min(y[1], self.wave_edges[-1])
        if lo >= hi or x[1] <= self.time_edges[0] or x[0] >= self.time_edges[-1]:
            return
        # Align bins to actual device rows, including fractional pans and Retina.
        transform = painter.deviceTransform()
        start, step, rows = physical_rows(lo, hi, transform.m22(), transform.dy())
        # The reduced rows outlive color-limit changes, so time navigation only re-quantises.
        if self._rows_key != (start, step, rows):
            self._means, self._rows_key, self._drawn_levels = self._reduce(start, step, rows), (start, step, rows), None
        if self._drawn_levels != self.levels:
            self.image, self._drawn_levels = self._raster(), self.levels
        target = QRectF(self.extent.left(), start, self.extent.width(), rows * step)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.setClipRect(self.extent, Qt.ClipOperation.IntersectClip)
        if self.time_deviation * abs(transform.m11()) <= .25:
            painter.drawImage(target, self.image)
        else:
            first, last = overlapping_cells(self.time_edges, x)
            for i in range(first, last):
                target.setLeft(self.time_edges[i])
                target.setRight(self.time_edges[i + 1])
                painter.drawImage(target, self.image, QRectF(i, 0, 1, rows))
        painter.restore()
        painter.setPen(pg.mkPen(MUTED, width=1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(self.extent)
