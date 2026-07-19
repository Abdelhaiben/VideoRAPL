"""PyQt5 entry point for the RAPL Monitor App."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime

from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QIcon, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QFrame,
    QGridLayout,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressDialog,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from collector import CollectorThread
from config import (
    APP_TITLE,
    DEFAULT_INCLUDE_POWER_ONLY_MODELS,
    MIN_COLLECTION_DURATION_S,
    RESULTS_CSV_COLUMNS,
    SESSION_FILENAME_FORMAT,
    SESSION_OUTPUT_DIR_PATH,
    setup_logging,
)
from utils import format_duration

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION_NOTE = (
    "Quiet capture mode: no model loading, inference, or graph rendering runs until you click FINISH."
)


class RecordingIndicator(QWidget):
    """Simple animated recording dot used on the collection screen."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pulse = 1.0
        self._active = False
        self.setFixedSize(24, 24)

    def set_active(self, active: bool) -> None:
        """Set the recording state without continuous repaint animation."""

        self._active = active
        self._pulse = 1.0
        self.update()

    def paintEvent(self, event) -> None:  # noqa: D401 - Qt event signature.
        """Paint the pulsing recording dot."""

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        color = QColor("#E74C3C" if self._active else "#95A5A6")
        color.setAlphaF(self._pulse if self._active else 1.0)

        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(self.rect().adjusted(2, 2, -2, -2))


class AnalysisWorker(QThread):
    """Load models and run analysis only after collection has finished."""

    completed = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        raw_data: list[dict],
        include_power_only_models: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._raw_data = raw_data
        self._include_power_only_models = include_power_only_models

    def run(self) -> None:
        """Execute analysis and return the result back to the UI thread."""

        try:
            from analyzer import Analyzer

            analyzer = Analyzer(include_power_only_models=self._include_power_only_models)
            result = analyzer.analyze(self._raw_data)
            self.completed.emit(result)
        except Exception as exc:  # pragma: no cover - defensive GUI error path.
            logger.exception("Unexpected analysis failure: %s", exc)
            self.failed.emit("Analysis failed. Check the log file for details.")


class MainWindow(QMainWindow):
    """Main application window with collection and results screens."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1200, 980)

        self.collector: CollectorThread | None = None
        self.analysis_worker: AnalysisWorker | None = None
        self.progress_dialog: QProgressDialog | None = None
        self.current_result: AnalysisResult | None = None
        self.session_started_at: datetime | None = None
        self.session_file_stem: str | None = None
        self.current_power_canvas: object | None = None
        self.current_timeline_canvas: object | None = None
        self.current_confidence_canvas: object | None = None

        self._build_ui()
        self._apply_styles()
        self._reset_collection_screen()

    def _build_ui(self) -> None:
        """Create the stacked collection and results screens."""

        self.stacked_widget = QStackedWidget()
        self.setCentralWidget(self.stacked_widget)

        self.collection_screen = self._build_collection_screen()
        self.results_screen = self._build_results_screen()
        self.stacked_widget.addWidget(self.collection_screen)
        self.stacked_widget.addWidget(self.results_screen)

    def _hero_header(self, title: str, subtitle: str, badge_text: str) -> QFrame:
        """Build a polished header card shared by both screens."""

        hero = QFrame()
        hero.setObjectName("heroCard")
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(24, 18, 24, 18)
        hero_layout.setSpacing(14)

        text_layout = QVBoxLayout()
        text_layout.setSpacing(6)

        badge = QLabel(badge_text)
        badge.setObjectName("heroBadge")

        title_label = QLabel(title)
        title_label.setObjectName("heroTitle")

        subtitle_label = QLabel(subtitle)
        subtitle_label.setObjectName("heroSubtitle")
        subtitle_label.setWordWrap(True)

        text_layout.addWidget(badge, alignment=Qt.AlignLeft)
        text_layout.addWidget(title_label)
        text_layout.addWidget(subtitle_label)
        hero_layout.addLayout(text_layout)
        hero_layout.addStretch(1)

        self._apply_card_shadow(hero, blur_radius=34, y_offset=14, alpha=34)
        return hero

    def _apply_card_shadow(
        self,
        widget: QWidget,
        blur_radius: int = 28,
        y_offset: int = 12,
        alpha: int = 28,
    ) -> None:
        """Keep cards visually flat to avoid extra compositing during capture."""

        widget.setGraphicsEffect(None)

    def _build_collection_screen(self) -> QWidget:
        """Build the initial collection screen."""

        screen = QWidget()
        layout = QVBoxLayout(screen)
        layout.setContentsMargins(56, 42, 56, 42)
        layout.setSpacing(22)

        layout.addWidget(
            self._hero_header(
                title=APP_TITLE,
                subtitle="Low-overhead RAPL capture now. ML workload analysis after finish.",
                badge_text="RAPL POWER SIGNATURES",
            )
        )

        card = QFrame()
        card.setObjectName("statusCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(30, 26, 30, 26)
        card_layout.setSpacing(18)

        status_caption = QLabel("Live Capture")
        status_caption.setObjectName("eyebrowLabel")
        card_layout.addWidget(status_caption)

        status_row = QHBoxLayout()
        status_row.setSpacing(16)
        self.recording_indicator = RecordingIndicator()
        status_row.addWidget(self.recording_indicator, alignment=Qt.AlignLeft)

        status_text_layout = QVBoxLayout()
        status_text_layout.setSpacing(8)
        self.status_label = QLabel("Status: Ready")
        self.elapsed_label = QLabel("Elapsed: 00:00")
        self.samples_label = QLabel("Samples collected: 0")
        for label in (self.status_label, self.elapsed_label, self.samples_label):
            label.setObjectName("statusValue")
            status_text_layout.addWidget(label)

        status_row.addLayout(status_text_layout)
        status_row.addStretch(1)
        card_layout.addLayout(status_row)
        self._apply_card_shadow(card)
        layout.addWidget(card)

        buttons_row = QHBoxLayout()
        buttons_row.setSpacing(16)
        self.start_button = QPushButton("START")
        self.finish_button = QPushButton("FINISH && ANALYZE")
        self.start_button.setObjectName("primaryButton")
        self.finish_button.setObjectName("primaryButton")
        self.start_button.clicked.connect(self.start_collection)
        self.finish_button.clicked.connect(self.finish_and_analyze)
        buttons_row.addWidget(self.start_button)
        buttons_row.addWidget(self.finish_button)
        layout.addLayout(buttons_row)

        options_card = QFrame()
        options_card.setObjectName("resultsCard")
        options_layout = QVBoxLayout(options_card)
        options_layout.setContentsMargins(22, 20, 22, 20)
        options_layout.setSpacing(10)

        self.power_only_checkbox = QCheckBox("Include power-only auxiliary model")
        self.power_only_checkbox.setChecked(DEFAULT_INCLUDE_POWER_ONLY_MODELS)
        self.power_only_checkbox.stateChanged.connect(self._on_power_only_option_changed)
        options_layout.addWidget(self.power_only_checkbox)

        power_only_note = QLabel(
            "Uses the attacker4 power-only model alongside the main 7-channel models. "
            "Leave this off if YouTube/VLC confusion gets worse."
        )
        power_only_note.setWordWrap(True)
        power_only_note.setObjectName("sessionInfo")
        options_layout.addWidget(power_only_note)
        self._apply_card_shadow(options_card)
        layout.addWidget(options_card)

        self.collection_note = QLabel(DEFAULT_COLLECTION_NOTE)
        self.collection_note.setWordWrap(True)
        self.collection_note.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.collection_note)
        layout.addStretch(1)
        return screen

    def _build_results_screen(self) -> QWidget:
        """Build the post-analysis results screen."""

        container = QWidget()
        outer_layout = QVBoxLayout(container)
        outer_layout.setContentsMargins(0, 0, 0, 0)

        scroll_area = QScrollArea()
        scroll_area.setObjectName("resultsScroll")
        scroll_area.setWidgetResizable(True)
        scroll_content = QWidget()
        scroll_content.setObjectName("resultsContent")
        layout = QVBoxLayout(scroll_content)
        layout.setContentsMargins(30, 24, 30, 24)
        layout.setSpacing(18)

        layout.addWidget(
            self._hero_header(
                title="Session Analysis Results",
                subtitle="Smoothed workload timeline, power signature, and confidence telemetry.",
                badge_text="ANALYSIS DASHBOARD",
            )
        )

        summary_card = self._build_summary_section()
        layout.addWidget(summary_card)

        timeline_card, self.timeline_canvas_layout = self._figure_card(
            "Detected Workload Timeline",
            minimum_canvas_height=220,
        )
        layout.addWidget(timeline_card)

        segment_card = QFrame()
        segment_card.setObjectName("resultsCard")
        segment_layout = QVBoxLayout(segment_card)
        segment_layout.setContentsMargins(22, 22, 22, 22)
        segment_layout.setSpacing(14)
        segment_title = QLabel("Detected Segments")
        segment_title.setObjectName("sectionTitle")
        segment_layout.addWidget(segment_title)
        self.segment_table = QTableWidget(0, 5)
        self.segment_table.setHorizontalHeaderLabels(["Label", "Start", "End", "Duration", "Confidence"])
        self.segment_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.segment_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.segment_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.segment_table.setAlternatingRowColors(True)
        self.segment_table.verticalHeader().setVisible(False)
        self.segment_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for column in range(1, 5):
            self.segment_table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeToContents)
        self.segment_table.setMinimumHeight(280)
        segment_layout.addWidget(self.segment_table)
        self._apply_card_shadow(segment_card)
        layout.addWidget(segment_card)

        power_card, self.power_canvas_layout = self._figure_card("Power Graph", minimum_canvas_height=460)
        layout.addWidget(power_card)

        confidence_card, self.confidence_canvas_layout = self._figure_card(
            "Confidence",
            minimum_canvas_height=320,
        )
        layout.addWidget(confidence_card)

        self.session_info_label = QLabel("Session info: waiting for analysis")
        self.session_info_label.setObjectName("sessionInfo")
        layout.addWidget(self.session_info_label)

        button_row = QHBoxLayout()
        button_row.setSpacing(12)
        self.export_png_button = QPushButton("Export PNG")
        self.save_csv_button = QPushButton("Save CSV")
        self.new_session_button = QPushButton("New Session")
        self.export_png_button.setObjectName("secondaryButton")
        self.save_csv_button.setObjectName("secondaryButton")
        self.new_session_button.setObjectName("ghostButton")
        self.export_png_button.clicked.connect(self.export_png)
        self.save_csv_button.clicked.connect(self.save_csv)
        self.new_session_button.clicked.connect(self.new_session)
        button_row.addWidget(self.export_png_button)
        button_row.addWidget(self.save_csv_button)
        button_row.addWidget(self.new_session_button)
        button_row.addStretch(1)
        layout.addLayout(button_row)

        scroll_area.setWidget(scroll_content)
        outer_layout.addWidget(scroll_area)
        return container

    def _build_summary_section(self) -> QFrame:
        """Build the top result summary card row."""

        section = QFrame()
        section.setObjectName("resultsCard")
        section_layout = QVBoxLayout(section)
        section_layout.setContentsMargins(22, 22, 22, 22)
        section_layout.setSpacing(16)

        title = QLabel("Session Summary")
        title.setObjectName("sectionTitle")
        section_layout.addWidget(title)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(12)

        self.summary_value_labels: dict[str, QLabel] = {}
        cards = [
            ("dominant", "Dominant Workload"),
            ("avg_confidence", "Average Confidence"),
            ("duration", "Duration"),
            ("samples", "Samples"),
            ("windows", "Windows"),
        ]
        for column, (key, title_text) in enumerate(cards):
            card, value_label = self._summary_card(title_text)
            self.summary_value_labels[key] = value_label
            grid.addWidget(card, 0, column)

        section_layout.addLayout(grid)
        self._apply_card_shadow(section)
        return section

    def _summary_card(self, title: str) -> tuple[QFrame, QLabel]:
        """Build one compact metric card used on the results screen."""

        card = QFrame()
        card.setObjectName("summaryCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(16, 14, 16, 14)
        card_layout.setSpacing(8)

        accent = QFrame()
        accent.setObjectName("summaryAccent")
        accent.setFixedHeight(3)

        caption = QLabel(title)
        caption.setObjectName("summaryCaption")
        value = QLabel("--")
        value.setObjectName("summaryValue")
        value.setWordWrap(True)

        card_layout.addWidget(accent)
        card_layout.addWidget(caption)
        card_layout.addWidget(value)
        card_layout.addStretch(1)
        self._apply_card_shadow(card, blur_radius=18, y_offset=8, alpha=22)
        return card, value

    def _figure_card(self, title: str, minimum_canvas_height: int) -> tuple[QFrame, QVBoxLayout]:
        """Build a reusable results card that hosts a matplotlib canvas."""

        card = QFrame()
        card.setObjectName("resultsCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(22, 22, 22, 22)
        layout.setSpacing(14)

        label = QLabel(title)
        label.setObjectName("sectionTitle")
        layout.addWidget(label)

        canvas_container = QWidget()
        canvas_layout = QVBoxLayout(canvas_container)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.setSpacing(0)
        canvas_container.setMinimumHeight(minimum_canvas_height)
        canvas_container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(canvas_container)
        self._apply_card_shadow(card)
        return card, canvas_layout

    def _apply_styles(self) -> None:
        """Apply one consistent dark thesis-dashboard stylesheet."""

        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #08111F;
                color: #E5E7EB;
                font-family: "Segoe UI", "SF Pro Text", "Helvetica Neue", Arial, sans-serif;
                font-size: 13px;
            }
            QScrollArea#resultsScroll {
                border: none;
                background: #08111F;
            }
            QWidget#resultsContent {
                background: #08111F;
            }
            QFrame#heroCard,
            QFrame#statusCard,
            QFrame#resultsCard {
                background: #101B2D;
                border: 1px solid #21324A;
                border-radius: 14px;
            }
            QFrame#summaryCard {
                background: #0B1526;
                border: 1px solid #243854;
                border-radius: 12px;
            }
            QFrame#summaryAccent {
                background: #22D3EE;
                border: none;
                border-radius: 2px;
            }
            QLabel {
                background: transparent;
                color: #E5E7EB;
            }
            QLabel#heroBadge {
                background: #0E2D45;
                color: #7DD3FC;
                border: 1px solid #1D4E75;
                border-radius: 9px;
                padding: 4px 10px;
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 1px;
                text-transform: uppercase;
            }
            QLabel#heroTitle {
                color: #F8FAFC;
                font-size: 28px;
                font-weight: 700;
            }
            QLabel#heroSubtitle,
            QLabel#sessionInfo {
                color: #8EA4C0;
                font-size: 14px;
            }
            QLabel#eyebrowLabel,
            QLabel#summaryCaption {
                color: #93A8C6;
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 1px;
                text-transform: uppercase;
            }
            QLabel#statusValue {
                color: #F8FAFC;
                font-size: 22px;
                font-weight: 700;
            }
            QLabel#sectionTitle {
                color: #F8FAFC;
                font-size: 16px;
                font-weight: 700;
            }
            QLabel#summaryValue {
                color: #F8FAFC;
                font-size: 21px;
                font-weight: 700;
            }
            QPushButton {
                background: #17243A;
                color: #E5E7EB;
                border: 1px solid #314563;
                border-radius: 10px;
                padding: 10px 20px;
                min-width: 104px;
                font-weight: 700;
            }
            QPushButton:hover {
                background: #20314D;
                border-color: #3E5B80;
            }
            QPushButton:pressed {
                background: #0E1A2C;
            }
            QPushButton:disabled {
                background: #111827;
                color: #64748B;
                border-color: #243244;
            }
            QPushButton#primaryButton {
                background: #0EA5E9;
                color: #02111F;
                border: 1px solid #38BDF8;
            }
            QPushButton#primaryButton:hover {
                background: #22D3EE;
            }
            QPushButton#secondaryButton {
                background: #132743;
                color: #DDF4FF;
                border-color: #256D9D;
            }
            QPushButton#ghostButton {
                background: #1F2937;
                color: #D1D5DB;
                border-color: #374151;
            }
            QCheckBox {
                color: #CAD5E2;
                spacing: 8px;
                background: transparent;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border-radius: 5px;
                border: 1px solid #3B536F;
                background: #0B1526;
            }
            QCheckBox::indicator:checked {
                background: #22D3EE;
                border-color: #67E8F9;
            }
            QTableWidget {
                background: #0B1526;
                alternate-background-color: #0E1A2C;
                color: #E5E7EB;
                border: 1px solid #243854;
                border-radius: 8px;
                gridline-color: #1F3048;
                selection-background-color: #123B5A;
                selection-color: #F8FAFC;
            }
            QTableWidget::item {
                padding: 8px 10px;
                border: none;
                color: #E5E7EB;
            }
            QTableWidget::item:selected {
                background: #123B5A;
                color: #F8FAFC;
            }
            QHeaderView::section {
                background: #122033;
                color: #CFE8FF;
                border: none;
                border-bottom: 1px solid #2C405E;
                padding: 10px 12px;
                font-weight: 700;
            }
            QTableCornerButton::section {
                background: #122033;
                border: none;
            }
            QScrollBar:vertical {
                background: #08111F;
                width: 12px;
                margin: 2px;
            }
            QScrollBar::handle:vertical {
                background: #334155;
                border-radius: 5px;
                min-height: 28px;
            }
            QScrollBar::handle:vertical:hover {
                background: #475569;
            }
            QScrollBar::add-line:vertical,
            QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QMessageBox {
                background: #101B2D;
                color: #E5E7EB;
            }
            QProgressDialog {
                background: #101B2D;
                color: #E5E7EB;
            }
            """
        )
        return

        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 1, y2: 1,
                    stop: 0 #F8FBFF,
                    stop: 0.45 #EFF7FF,
                    stop: 1 #F7F8FB
                );
                color: #111827;
                font-family: "SF Pro Text", "Segoe UI", "Helvetica Neue", Arial, sans-serif;
                font-size: 13px;
            }
            QScrollArea#resultsScroll {
                border: none;
                background: transparent;
            }
            QWidget#resultsContent {
                background: transparent;
            }
            QFrame#heroCard {
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 1, y2: 1,
                    stop: 0 rgba(255, 255, 255, 244),
                    stop: 0.55 rgba(239, 249, 255, 235),
                    stop: 1 rgba(255, 255, 255, 225)
                );
                border: 1px solid rgba(255, 255, 255, 215);
                border-radius: 28px;
            }
            QLabel#heroBadge {
                background: rgba(14, 165, 233, 28);
                color: #0369A1;
                border: 1px solid rgba(14, 165, 233, 54);
                border-radius: 12px;
                padding: 5px 11px;
                font-size: 11px;
                font-weight: 800;
                letter-spacing: 1.0px;
            }
            QLabel#heroTitle {
                background: transparent;
                color: #0F172A;
                font-size: 30px;
                font-weight: 800;
                letter-spacing: -0.4px;
            }
            QLabel#heroSubtitle {
                background: transparent;
                color: #64748B;
                font-size: 14px;
                line-height: 145%;
            }
            QFrame#statusCard, QFrame#resultsCard {
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 1, y2: 1,
                    stop: 0 rgba(255, 255, 255, 244),
                    stop: 0.62 rgba(248, 252, 255, 235),
                    stop: 1 rgba(255, 255, 255, 224)
                );
                border: 1px solid rgba(203, 213, 225, 150);
                border-radius: 22px;
            }
            QFrame#summaryCard {
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 1, y2: 1,
                    stop: 0 rgba(255, 255, 255, 250),
                    stop: 1 rgba(240, 249, 255, 225)
                );
                border: 1px solid rgba(226, 232, 240, 190);
                border-radius: 18px;
            }
            QFrame#summaryAccent {
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 1, y2: 0,
                    stop: 0 #38BDF8,
                    stop: 0.5 #2563EB,
                    stop: 1 #A78BFA
                );
                border: none;
                border-radius: 2px;
            }
            QLabel#eyebrowLabel {
                background: transparent;
                color: #0284C7;
                font-size: 11px;
                font-weight: 800;
                letter-spacing: 1.2px;
                text-transform: uppercase;
            }
            QLabel#statusValue {
                background: transparent;
                color: #0F172A;
                font-size: 16px;
                font-weight: 650;
            }
            QLabel#sectionTitle {
                background: transparent;
                font-size: 16px;
                font-weight: 800;
                color: #0F172A;
                letter-spacing: -0.1px;
            }
            QLabel#summaryCaption {
                font-size: 11px;
                color: #64748B;
                font-weight: 800;
                letter-spacing: 0.4px;
                text-transform: uppercase;
                background: transparent;
            }
            QLabel#summaryValue {
                font-size: 21px;
                font-weight: 800;
                color: #0F172A;
                background: transparent;
            }
            QLabel#sessionInfo {
                font-size: 13px;
                color: #64748B;
                background: transparent;
                padding: 4px 2px;
            }
            QCheckBox {
                background: transparent;
                color: #0F172A;
                font-weight: 650;
                spacing: 10px;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border-radius: 6px;
                border: 1px solid rgba(148, 163, 184, 190);
                background: rgba(255, 255, 255, 210);
            }
            QCheckBox::indicator:checked {
                background: #2563EB;
                border: 1px solid #2563EB;
            }
            QPushButton {
                background: rgba(255, 255, 255, 220);
                color: #1E293B;
                border: 1px solid rgba(148, 163, 184, 130);
                border-radius: 18px;
                padding: 11px 22px;
                font-weight: 750;
                min-height: 18px;
            }
            QPushButton#primaryButton {
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 1, y2: 1,
                    stop: 0 #38BDF8,
                    stop: 0.55 #2563EB,
                    stop: 1 #1D4ED8
                );
                color: white;
                border: none;
            }
            QPushButton#secondaryButton {
                background: rgba(255, 255, 255, 235);
                color: #1D4ED8;
                border: 1px solid rgba(37, 99, 235, 90);
            }
            QPushButton#ghostButton {
                background: rgba(241, 245, 249, 180);
                color: #334155;
                border: 1px solid rgba(148, 163, 184, 95);
            }
            QPushButton:hover {
                background: rgba(239, 246, 255, 240);
                border: 1px solid rgba(37, 99, 235, 120);
            }
            QPushButton#primaryButton:hover {
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 1, y2: 1,
                    stop: 0 #7DD3FC,
                    stop: 0.55 #3B82F6,
                    stop: 1 #2563EB
                );
            }
            QPushButton:disabled {
                background: rgba(203, 213, 225, 150);
                color: rgba(100, 116, 139, 185);
                border: 1px solid rgba(203, 213, 225, 100);
            }
            QTableWidget {
                border: 1px solid rgba(226, 232, 240, 190);
                border-radius: 16px;
                background: rgba(255, 255, 255, 232);
                alternate-background-color: rgba(248, 250, 252, 210);
                gridline-color: rgba(226, 232, 240, 170);
                selection-background-color: rgba(219, 234, 254, 230);
                selection-color: #0F172A;
            }
            QTableWidget::item {
                padding: 10px;
                border: none;
            }
            QHeaderView::section {
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 1, y2: 0,
                    stop: 0 #EFF6FF,
                    stop: 1 #F8FAFC
                );
                color: #334155;
                border: none;
                border-bottom: 1px solid rgba(203, 213, 225, 155);
                padding: 10px;
                font-weight: 800;
            }
            QScrollBar:vertical {
                background: transparent;
                width: 12px;
                margin: 8px 2px 8px 2px;
            }
            QScrollBar::handle:vertical {
                background: rgba(148, 163, 184, 135);
                border-radius: 6px;
                min-height: 36px;
            }
            QScrollBar::handle:vertical:hover {
                background: rgba(100, 116, 139, 160);
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QMessageBox, QProgressDialog {
                background: #F8FBFF;
            }
            """
        )

        # Final theme override: dark, serious, and cheap to repaint. The bright
        # glass experiment looked too playful and used heavier visual effects.
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #0B1120;
                color: #E5E7EB;
                font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
                font-size: 13px;
            }
            QScrollArea#resultsScroll {
                border: none;
                background: transparent;
            }
            QWidget#resultsContent {
                background: transparent;
            }
            QFrame#heroCard {
                background: #111827;
                border: 1px solid #1F3A5F;
                border-radius: 18px;
            }
            QLabel#heroBadge {
                background: #0B253A;
                color: #67E8F9;
                border: 1px solid #155E75;
                border-radius: 10px;
                padding: 5px 11px;
                font-size: 11px;
                font-weight: 800;
                letter-spacing: 1px;
            }
            QLabel#heroTitle {
                background: transparent;
                color: #F8FAFC;
                font-size: 28px;
                font-weight: 800;
            }
            QLabel#heroSubtitle {
                background: transparent;
                color: #94A3B8;
                font-size: 14px;
            }
            QFrame#statusCard, QFrame#resultsCard {
                background: #111827;
                border: 1px solid #243B55;
                border-radius: 16px;
            }
            QFrame#summaryCard {
                background: #0F172A;
                border: 1px solid #1E3A5F;
                border-radius: 14px;
            }
            QFrame#summaryAccent {
                background: #22D3EE;
                border: none;
                border-radius: 2px;
            }
            QLabel#eyebrowLabel {
                background: transparent;
                color: #67E8F9;
                font-size: 11px;
                font-weight: 800;
                letter-spacing: 1px;
                text-transform: uppercase;
            }
            QLabel#statusValue {
                background: transparent;
                color: #E5E7EB;
                font-size: 16px;
                font-weight: 650;
            }
            QLabel#sectionTitle {
                background: transparent;
                color: #F8FAFC;
                font-size: 16px;
                font-weight: 800;
            }
            QLabel#summaryCaption {
                background: transparent;
                color: #94A3B8;
                font-size: 11px;
                font-weight: 800;
                letter-spacing: 0.4px;
                text-transform: uppercase;
            }
            QLabel#summaryValue {
                background: transparent;
                color: #F8FAFC;
                font-size: 21px;
                font-weight: 800;
            }
            QLabel#sessionInfo {
                background: transparent;
                color: #94A3B8;
                font-size: 13px;
                padding: 4px 2px;
            }
            QCheckBox {
                background: transparent;
                color: #CBD5E1;
                font-weight: 650;
                spacing: 10px;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border-radius: 5px;
                border: 1px solid #475569;
                background: #0F172A;
            }
            QCheckBox::indicator:checked {
                background: #0891B2;
                border: 1px solid #22D3EE;
            }
            QPushButton {
                background: #1E293B;
                color: #E2E8F0;
                border: 1px solid #334155;
                border-radius: 14px;
                padding: 10px 20px;
                font-weight: 750;
                min-height: 18px;
            }
            QPushButton#primaryButton {
                background: #0891B2;
                color: white;
                border: 1px solid #22D3EE;
            }
            QPushButton#secondaryButton {
                background: #0F172A;
                color: #67E8F9;
                border: 1px solid #155E75;
            }
            QPushButton#ghostButton {
                background: #111827;
                color: #CBD5E1;
                border: 1px solid #334155;
            }
            QPushButton:hover {
                background: #243B55;
                border: 1px solid #22D3EE;
            }
            QPushButton#primaryButton:hover {
                background: #0E7490;
            }
            QPushButton:disabled {
                background: #1E293B;
                color: #64748B;
                border: 1px solid #334155;
            }
            QTableWidget {
                border: 1px solid #243B55;
                border-radius: 12px;
                background: #0F172A;
                alternate-background-color: #111827;
                gridline-color: #1E293B;
                selection-background-color: #164E63;
                selection-color: #F8FAFC;
            }
            QTableWidget::item {
                padding: 9px;
                border: none;
            }
            QHeaderView::section {
                background: #111827;
                color: #A5F3FC;
                border: none;
                border-bottom: 1px solid #243B55;
                padding: 9px;
                font-weight: 800;
            }
            QScrollBar:vertical {
                background: transparent;
                width: 12px;
                margin: 8px 2px 8px 2px;
            }
            QScrollBar::handle:vertical {
                background: #334155;
                border-radius: 6px;
                min-height: 36px;
            }
            QScrollBar::handle:vertical:hover {
                background: #475569;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QMessageBox, QProgressDialog {
                background: #111827;
                color: #E5E7EB;
            }
            """
        )

    def _reload_analyzer(self) -> None:
        """Keep model loading deferred until FINISH is clicked."""

        return

    def _on_power_only_option_changed(self, *_args) -> None:
        """Refresh model discovery when the power-only toggle changes while idle."""

        is_busy = (
            (self.collector is not None and self.collector.isRunning())
            or (self.analysis_worker is not None and self.analysis_worker.isRunning())
        )
        if is_busy:
            return

        self._reset_collection_screen()

    def _validate_model_availability(self) -> None:
        """Model discovery is intentionally delayed until post-collection analysis."""

        return

    def _reset_collection_screen(self) -> None:
        """Restore the collection screen to its idle state."""

        self.recording_indicator.set_active(False)
        self.status_label.setText("Status: Ready")
        self.elapsed_label.setText("Elapsed: 00:00")
        self.samples_label.setText("Samples collected: 0")
        self.collection_note.setText(DEFAULT_COLLECTION_NOTE)
        self.start_button.setEnabled(True)
        self.finish_button.setEnabled(False)
        self.power_only_checkbox.setEnabled(True)
        self.export_png_button.setEnabled(False)
        self.save_csv_button.setEnabled(False)

    def _prepare_collector(self) -> None:
        """Create a fresh collector thread for the next session."""

        if self.collector is not None and self.collector.isRunning():
            self.collector.stop_collection()
            self.collector.wait(3000)

        self.collector = CollectorThread(self)
        self.collector.tick.connect(self._on_collection_tick)
        self.collector.error.connect(self._on_collection_error)

    def start_collection(self) -> None:
        """Start the low-overhead collection session."""

        self.current_result = None
        self.session_started_at = datetime.now()
        self.session_file_stem = self.session_started_at.strftime(SESSION_FILENAME_FORMAT)
        self._prepare_collector()
        self.collector.start_collection()

        self.recording_indicator.set_active(True)
        self.status_label.setText("Status: Recording")
        self.elapsed_label.setText("Elapsed: 00:00")
        self.samples_label.setText("Samples collected: 0")
        self.start_button.setEnabled(False)
        self.finish_button.setEnabled(True)
        self.power_only_checkbox.setEnabled(False)
        logger.info("Started collection session %s", self.session_file_stem)

    def finish_and_analyze(self) -> None:
        """Stop collection, validate duration, and launch analysis."""

        if self.collector is None:
            return

        elapsed_s = self.collector.get_elapsed_seconds()
        if elapsed_s < MIN_COLLECTION_DURATION_S:
            QMessageBox.warning(
                self,
                APP_TITLE,
                f"Session too short. Please collect at least {MIN_COLLECTION_DURATION_S} seconds of data.",
            )
            return

        self.collector.stop_collection()
        self.collector.wait(4000)
        raw_data = self.collector.get_raw_data()

        self.recording_indicator.set_active(False)
        self.status_label.setText("Status: Analyzing...")
        self.finish_button.setEnabled(False)
        self.power_only_checkbox.setEnabled(False)
        self._show_progress_dialog()

        self.analysis_worker = AnalysisWorker(
            raw_data=raw_data,
            include_power_only_models=self.power_only_checkbox.isChecked(),
            parent=self,
        )
        self.analysis_worker.completed.connect(self._on_analysis_complete)
        self.analysis_worker.failed.connect(self._on_analysis_failed)
        self.analysis_worker.start()
        logger.info("Started analysis for session %s", self.session_file_stem)

    def _on_collection_tick(self, elapsed_s: float, sample_count: int) -> None:
        """Update the collection screen status labels."""

        self.elapsed_label.setText(f"Elapsed: {format_duration(elapsed_s)}")
        self.samples_label.setText(f"Samples collected: {sample_count:,}")

    def _on_collection_error(self, message: str) -> None:
        """Handle collection-time access errors from the background thread."""

        self.recording_indicator.set_active(False)
        self.status_label.setText("Status: Ready")
        self.start_button.setEnabled(True)
        self.finish_button.setEnabled(False)
        self.power_only_checkbox.setEnabled(True)
        QMessageBox.critical(self, APP_TITLE, message)

    def _show_progress_dialog(self) -> None:
        """Show a simple indeterminate progress dialog during analysis."""

        self.progress_dialog = QProgressDialog("Analyzing session data... please wait", None, 0, 0, self)
        self.progress_dialog.setWindowTitle(APP_TITLE)
        self.progress_dialog.setWindowModality(Qt.ApplicationModal)
        self.progress_dialog.setCancelButton(None)
        self.progress_dialog.setMinimumDuration(0)
        self.progress_dialog.setAutoClose(False)
        self.progress_dialog.setAutoReset(False)
        self.progress_dialog.show()

    def _close_progress_dialog(self) -> None:
        """Close the analysis progress dialog if it is visible."""

        if self.progress_dialog is not None:
            self.progress_dialog.close()
            self.progress_dialog.deleteLater()
            self.progress_dialog = None

    def _on_analysis_complete(self, result: AnalysisResult) -> None:
        """Handle successful completion of the analysis worker."""

        self._close_progress_dialog()
        self.analysis_worker = None

        if not result.success:
            self.status_label.setText("Status: Ready")
            self.start_button.setEnabled(True)
            self.power_only_checkbox.setEnabled(True)
            QMessageBox.warning(self, APP_TITLE, result.error_message)
            return

        self.current_result = result
        self._populate_results(result)
        self._save_summary_json(silent=True)
        self.stacked_widget.setCurrentWidget(self.results_screen)
        logger.info("Analysis complete for session %s", self.session_file_stem)

    def _on_analysis_failed(self, message: str) -> None:
        """Handle unexpected worker failures."""

        self._close_progress_dialog()
        self.analysis_worker = None
        self.status_label.setText("Status: Ready")
        self.start_button.setEnabled(True)
        self.power_only_checkbox.setEnabled(True)
        QMessageBox.critical(self, APP_TITLE, message)

    def _populate_results(self, result: AnalysisResult) -> None:
        """Render figures, segment list, and session summary on the results screen."""

        from visualizer import Visualizer

        visualizer = Visualizer()
        self._set_canvas(
            layout=self.timeline_canvas_layout,
            figure=visualizer.create_timeline_bar(result.segments, result.total_duration_s),
            attribute_name="current_timeline_canvas",
        )
        self._set_canvas(
            layout=self.power_canvas_layout,
            figure=visualizer.create_power_graph(result.raw_df, result.segments),
            attribute_name="current_power_canvas",
        )
        self._set_canvas(
            layout=self.confidence_canvas_layout,
            figure=visualizer.create_confidence_plot(result.windows_df),
            attribute_name="current_confidence_canvas",
        )

        self._update_summary_cards(result)
        self._populate_segment_table(result.segments)

        model_summary = " + ".join(result.models_used) or "None"
        power_only_text = "On" if result.include_power_only_models else "Off"
        self.session_info_label.setText(
            "Session info: Duration "
            f"{format_duration(result.total_duration_s)} | "
            f"{result.sample_count:,} samples | "
            f"{result.window_count} windows | "
            f"Power-only aux: {power_only_text} | "
            f"Models: {model_summary}"
        )
        self.export_png_button.setEnabled(True)
        self.save_csv_button.setEnabled(True)

    def _update_summary_cards(self, result: AnalysisResult) -> None:
        """Update the top summary cards from the finished analysis result."""

        dominant_segment = max(result.segments, key=lambda segment: segment.get("duration_s", 0.0), default=None)
        dominant_label = dominant_segment["display_label"] if dominant_segment else "Uncertain"
        avg_confidence = (
            float(result.windows_df["confidence"].mean())
            if not result.windows_df.empty and "confidence" in result.windows_df.columns
            else 0.0
        )

        values = {
            "dominant": dominant_label,
            "avg_confidence": f"{avg_confidence:.0%}",
            "duration": format_duration(result.total_duration_s),
            "samples": f"{result.sample_count:,}",
            "windows": f"{result.window_count:,}",
        }
        for key, value in values.items():
            if key in self.summary_value_labels:
                self.summary_value_labels[key].setText(value)

    def _reset_summary_cards(self) -> None:
        """Reset result summary cards when starting a new session."""

        if not hasattr(self, "summary_value_labels"):
            return
        for value_label in self.summary_value_labels.values():
            value_label.setText("--")

    def _populate_segment_table(self, segments: list[dict]) -> None:
        """Render smoothed final segments in a readable results table."""

        self.segment_table.setRowCount(len(segments))
        for row, segment in enumerate(segments):
            color_square = QPixmap(14, 14)
            color_square.fill(QColor(segment["color"]))

            label_item = QTableWidgetItem(segment["display_label"])
            label_item.setIcon(QIcon(color_square))
            label_item.setForeground(QBrush(QColor("#E5E7EB")))
            label_item.setTextAlignment(Qt.AlignVCenter | Qt.AlignLeft)

            values = [
                label_item,
                QTableWidgetItem(format_duration(segment["start_time"])),
                QTableWidgetItem(format_duration(segment["end_time"])),
                QTableWidgetItem(format_duration(segment["duration_s"])),
                QTableWidgetItem(f"{segment['avg_confidence']:.0%}"),
            ]

            for column, item in enumerate(values):
                if column > 0:
                    item.setTextAlignment(Qt.AlignCenter)
                self.segment_table.setItem(row, column, item)
            self.segment_table.setRowHeight(row, 40)

        self.segment_table.resizeColumnsToContents()
        self.segment_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)

    def _contrast_brush(self, hex_color: str) -> QBrush:
        """Choose readable text color for a colored workload table cell."""

        color = QColor(hex_color)
        return QBrush(QColor("#1F2933" if color.lightness() > 170 else "#FFFFFF"))

    def _set_canvas(self, layout: QVBoxLayout, figure, attribute_name: str) -> None:
        """Replace the existing figure canvas in a layout."""

        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

        current_canvas = getattr(self, attribute_name)
        if current_canvas is not None:
            layout.removeWidget(current_canvas)
            current_canvas.setParent(None)
            current_canvas.deleteLater()

        canvas = FigureCanvas(figure)
        container = layout.parentWidget()
        if container is not None:
            canvas.setMinimumHeight(container.minimumHeight())
        canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(canvas)
        setattr(self, attribute_name, canvas)

    def export_png(self) -> None:
        """Save the power graph as a high-resolution PNG."""

        if self.current_power_canvas is None or self.session_file_stem is None:
            return

        output_path = SESSION_OUTPUT_DIR_PATH / f"session_{self.session_file_stem}_power_graph.png"
        self.current_power_canvas.figure.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info("Exported power graph PNG to %s", output_path)
        QMessageBox.information(self, APP_TITLE, f"Saved PNG to:\n{output_path}")

    def _summary_payload(self) -> dict:
        """Build the session summary payload used for JSON export."""

        if self.current_result is None:
            return {}

        session_date = self.session_started_at or datetime.now()
        return {
            "session_date": session_date.strftime("%Y-%m-%d %H:%M:%S"),
            "total_duration_s": float(self.current_result.total_duration_s),
            "sample_count": int(self.current_result.sample_count),
            "window_count": int(self.current_result.window_count),
            "include_power_only_models": bool(self.current_result.include_power_only_models),
            "models_used": self.current_result.models_used,
            "segments": [
                {
                    "label": segment["label"],
                    "display_label": segment["display_label"],
                    "start_time": float(segment["start_time"]),
                    "end_time": float(segment["end_time"]),
                    "duration_s": float(segment["duration_s"]),
                    "avg_confidence": float(segment["avg_confidence"]),
                }
                for segment in self.current_result.segments
            ],
        }

    def _save_summary_json(self, silent: bool = False) -> None:
        """Persist the current session summary JSON to the session folder."""

        if self.current_result is None or self.session_file_stem is None:
            return

        summary_path = SESSION_OUTPUT_DIR_PATH / f"session_{self.session_file_stem}_summary.json"
        summary_path.write_text(json.dumps(self._summary_payload(), indent=2), encoding="utf-8")
        logger.info("Saved summary JSON to %s", summary_path)
        if not silent:
            QMessageBox.information(self, APP_TITLE, f"Saved summary to:\n{summary_path}")

    def save_csv(self) -> None:
        """Save the per-window CSV and summary JSON for the current session."""

        if self.current_result is None or self.session_file_stem is None:
            return

        csv_path = SESSION_OUTPUT_DIR_PATH / f"session_{self.session_file_stem}_results.csv"

        export_df = self.current_result.windows_df.copy()
        for column in RESULTS_CSV_COLUMNS:
            if column not in export_df.columns:
                export_df[column] = 0.0 if column not in {"display_label", "predicted_label"} else ""
        export_df = export_df[RESULTS_CSV_COLUMNS]
        export_df.to_csv(csv_path, index=False)

        self._save_summary_json(silent=True)
        logger.info("Saved CSV to %s", csv_path)
        QMessageBox.information(self, APP_TITLE, f"Saved results to:\n{csv_path}")

    def new_session(self) -> None:
        """Clear results and return the user to the collection screen."""

        self.current_result = None
        self.session_started_at = None
        self.session_file_stem = None
        self._clear_results_view()
        self.segment_table.setRowCount(0)
        self._reset_summary_cards()
        self.session_info_label.setText("Session info: waiting for analysis")
        self._reset_collection_screen()
        self.stacked_widget.setCurrentWidget(self.collection_screen)

    def _clear_results_view(self) -> None:
        """Remove any existing matplotlib canvases from the results screen."""

        for layout, attribute_name in (
            (self.timeline_canvas_layout, "current_timeline_canvas"),
            (self.power_canvas_layout, "current_power_canvas"),
            (self.confidence_canvas_layout, "current_confidence_canvas"),
        ):
            current_canvas = getattr(self, attribute_name)
            if current_canvas is None:
                continue
            layout.removeWidget(current_canvas)
            current_canvas.setParent(None)
            current_canvas.deleteLater()
            setattr(self, attribute_name, None)

    def closeEvent(self, event) -> None:  # noqa: D401 - Qt event signature.
        """Stop worker threads cleanly when the window closes."""

        if self.collector is not None and self.collector.isRunning():
            self.collector.stop_collection()
            self.collector.wait(3000)

        if self.analysis_worker is not None and self.analysis_worker.isRunning():
            self.analysis_worker.wait(3000)

        self._close_progress_dialog()
        super().closeEvent(event)


def main() -> int:
    """Create and run the PyQt5 application."""

    setup_logging()
    logger.info("Launching %s", APP_TITLE)

    application = QApplication(sys.argv)
    application.setApplicationName(APP_TITLE)
    window = MainWindow()
    window.show()
    return application.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
