"""The browser viewer: a stdlib HTTP server plus one HTML page for browsing recordings, tuning analysis
parameters live and watching results from running scripts.

    ephys-viewer --demo
    ephys-viewer /Volumes/Extreme/RippleDetection      # or with no path: the configured data root

Results the viewer saves still go to ``<recording>/dataanalyzer/`` so existing sessions keep working.
"""

from .server import DataServer, LiveStore, serve, serve_in_background

__all__ = ["DataServer", "LiveStore", "serve", "serve_in_background"]
