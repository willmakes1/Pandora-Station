"""Shared presentation for settings pages; owns no configuration or defaults."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QScrollArea, QSizePolicy, QTabWidget, QVBoxLayout, QWidget


class SettingsSections(QWidget):
    """Basic and Advanced share the app theme and independent scroll positions."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(0)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.tabs.setAccessibleName('Settings detail level')
        self.tabs.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        outer.addWidget(self.tabs)
        self.basic_scroll, self.basic = self._page('Basic')
        self.advanced_scroll, self.advanced = self._page('Advanced')
        self.tabs.setTabToolTip(0, 'Everyday controls and commonly used settings.')
        self.tabs.setTabToolTip(1, 'Detailed settings, tuning and instructions. Switching views preserves every value.')

    def _page(self, title):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(0)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setAccessibleName(title + ' settings')
        body = QWidget()
        body.setMinimumWidth(0)
        content = QVBoxLayout(body)
        content.setContentsMargins(12, 12, 12, 12)
        content.setSpacing(14)
        content.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll.setWidget(body)
        self.tabs.addTab(scroll, title)
        return scroll, content

    def add_card(self, widget, *, advanced=False):
        widget.setMinimumWidth(0)
        (self.advanced if advanced else self.basic).addWidget(widget)
        return widget

    def reveal(self, widget):
        """Allow a compact summary link to reveal its existing detailed control."""
        for index, scroll in enumerate((self.basic_scroll, self.advanced_scroll)):
            if scroll.widget().isAncestorOf(widget):
                self.tabs.setCurrentIndex(index)
                scroll.ensureWidgetVisible(widget, 16, 24)
                widget.setFocus(Qt.FocusReason.OtherFocusReason)
                return True
        return False
