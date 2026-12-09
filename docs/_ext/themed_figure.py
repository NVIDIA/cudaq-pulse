# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A figure drawn once per theme.

``.. themed-figure:: figures/name.svg`` takes the options of ``figure`` and
shows ``name.svg`` in the light theme and ``name-dark.svg`` in the dark one,
under one caption. The two images carry the theme's ``only-light`` and
``only-dark`` classes, which follow the reader's theme switch and keep the
dark image out of the theme's dimming of images in dark mode. They sit in a
container of their own, since the theme hides a caption that follows a
hidden image directly.

``.. themed-thumbnail:: figures/name.svg`` shows the same pair with no
figure and no caption, as the picture of a card that links to the page the
figure is on. Its alt text is the title the SVG file carries, which is short.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

from docutils import nodes
from docutils.parsers.rst import Directive
from docutils.parsers.rst.directives.images import Figure

_SVG = "{http://www.w3.org/2000/svg}"


class ThemedFigure(Figure):
    def run(self) -> list[nodes.Node]:
        result = super().run()
        figure = result[0]
        if not isinstance(figure, nodes.figure):
            return result
        light = next(iter(figure.findall(nodes.image)))
        uri = PurePosixPath(light["uri"])
        dark = light.deepcopy()
        dark["uri"] = str(uri.with_name(f"{uri.stem}-dark{uri.suffix}"))
        light["classes"].append("only-light")
        dark["classes"].append("only-dark")
        holder = light.parent
        box = nodes.container(classes=["themed-figure"])
        holder.replace(light, box)
        box += [light, dark]
        return result


class ThemedThumbnail(Directive):
    required_arguments = 1

    def run(self) -> list[nodes.Node]:
        env = self.state.document.settings.env
        light = PurePosixPath(self.arguments[0])
        dark = light.with_name(f"{light.stem}-dark{light.suffix}")
        relative, path = env.relfn2path(str(light), env.docname)
        env.note_dependency(relative)
        if not Path(path).is_file():
            raise self.error(f"{light} is not a file")
        title = ET.parse(path).getroot().find(f"{_SVG}title")
        alt = " ".join((title.text or "").split()) if title is not None else ""
        if not alt:
            raise self.error(f"{light.name} has no title for its alt text")
        box = nodes.container(classes=["themed-figure", "themed-thumbnail"])
        for uri, theme in ((light, "only-light"), (dark, "only-dark")):
            box += nodes.image(uri=str(uri), alt=alt, classes=[theme], width="100%")
        return [box]


def setup(app):
    app.add_directive("themed-figure", ThemedFigure)
    app.add_directive("themed-thumbnail", ThemedThumbnail)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
