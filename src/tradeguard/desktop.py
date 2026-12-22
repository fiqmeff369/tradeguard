"""TradeGuard Studio — project-first native desktop application."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any

import customtkinter as ctk

from tradeguard.project_audit import run_quick_audit, scan_project

APP_NAME = "TradeGuard Studio"
APP_VERSION = "0.7.0"
REPORT_DIR = Path.home() / ".tradeguard" / "reports"
REPORT_FILE = REPORT_DIR / "history.json"

BG = "#111814"
SURFACE = "#18221C"
CARD = "#1D2A22"
CARD_ALT = "#222F27"
BORDER = "#304238"
TEXT = "#EDF3EE"
MUTED = "#9BAAA0"
GREEN = "#69B58A"
GREEN_DARK = "#2D6948"
YELLOW = "#D4A65C"
RED = "#D97770"
GREY = "#A1AAA4"


def _json_text(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


def _status_color(status: str) -> str:
    return {
        "PASS": GREEN,
        "WARNING": YELLOW,
        "FAIL": RED,
        "NOT RUN": GREY,
        "REVIEW": YELLOW,
    }.get(status, MUTED)


class TradeGuardDesktop(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("green")

        self.title(f"{APP_NAME} {APP_VERSION}")
        self.geometry("1320x860")
        self.minsize(1100, 740)
        self.configure(fg_color=BG)

        self.project_path: Path | None = None
        self.project_scan: dict[str, Any] | None = None
        self.current_audit: dict[str, Any] | None = None
        self.records = self._load_records()
        self.page_frames: dict[str, ctk.CTkFrame] = {}

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        self.main = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        self.main.grid(row=0, column=1, sticky="nsew")
        self.main.grid_columnconfigure(0, weight=1)
        self.main.grid_rowconfigure(1, weight=1)
        self._build_topbar()
        self._build_pages()
        self.show_page("Quick Audit")
        self.protocol("WM_DELETE_WINDOW", self.destroy)

    # ------------------------------------------------------------------ storage
    def _load_records(self) -> list[dict[str, Any]]:
        try:
            if REPORT_FILE.exists():
                data = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data[:100]
        except (OSError, json.JSONDecodeError):
            pass
        return []

    def _save_records(self) -> None:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_FILE.write_text(_json_text(self.records[:100]), encoding="utf-8")

    def _save_audit(self, audit: dict[str, Any]) -> None:
        self.records.insert(0, audit)
        self.records = self.records[:100]
        self.current_audit = audit
        self._save_records()

    # ------------------------------------------------------------------ shell
    def _build_sidebar(self) -> None:
        sidebar = ctk.CTkFrame(self, width=248, fg_color="#0D130F", corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_rowconfigure(7, weight=1)

        ctk.CTkLabel(
            sidebar, text="TRADEGUARD", text_color=TEXT,
            font=ctk.CTkFont(size=23, weight="bold")
        ).grid(row=0, column=0, padx=22, pady=(28, 2), sticky="w")
        ctk.CTkLabel(
            sidebar, text="STUDIO  /  PROJECT AUDIT", text_color="#85A28E",
            font=ctk.CTkFont(size=9, weight="bold")
        ).grid(row=1, column=0, padx=23, pady=(0, 28), sticky="w")

        self.nav_buttons: dict[str, ctk.CTkButton] = {}
        nav = [
            ("Quick Audit", "◈   Quick Audit"),
            ("Reports", "▤   Audit Reports"),
            ("Capabilities", "◎   What TradeGuard checks"),
        ]
        for index, (key, label) in enumerate(nav, start=2):
            button = ctk.CTkButton(
                sidebar, text=label, anchor="w", height=43, corner_radius=7,
                fg_color="transparent", hover_color="#24362A", text_color="#DCE8DF",
                font=ctk.CTkFont(size=12, weight="bold"),
                command=lambda page=key: self.show_page(page),
            )
            button.grid(row=index, column=0, padx=13, pady=4, sticky="ew")
            self.nav_buttons[key] = button

        ctk.CTkFrame(sidebar, height=1, fg_color=BORDER).grid(
            row=6, column=0, padx=17, pady=18, sticky="ew"
        )
        support = ctk.CTkFrame(sidebar, fg_color="#1A2820", corner_radius=9)
        support.grid(row=8, column=0, padx=13, pady=(12, 10), sticky="ew")
        ctk.CTkLabel(
            support, text="SUPPORT OPEN SOURCE", text_color="#98AE9F",
            font=ctk.CTkFont(size=9, weight="bold")
        ).pack(anchor="w", padx=12, pady=(12, 3))
        ctk.CTkLabel(
            support, text="Traktir kopi  ☕", text_color=TEXT,
            font=ctk.CTkFont(size=14, weight="bold")
        ).pack(anchor="w", padx=12)
        ctk.CTkLabel(
            support, text="DANA  085947305271", text_color="#B9C9BE",
            font=ctk.CTkFont(size=11)
        ).pack(anchor="w", padx=12, pady=(4, 12))
        ctk.CTkLabel(
            sidebar, text=f"Open source  ·  MIT  ·  v{APP_VERSION}",
            text_color="#738379", font=ctk.CTkFont(size=9)
        ).grid(row=9, column=0, padx=12, pady=(0, 15))

    def _build_topbar(self) -> None:
        top = ctk.CTkFrame(self.main, height=58, fg_color="#17211B", corner_radius=0)
        top.grid(row=0, column=0, sticky="ew")
        top.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            top, text="LOCAL WORKSPACE", text_color="#9DAFA2",
            font=ctk.CTkFont(size=9, weight="bold")
        ).grid(row=0, column=0, padx=27, pady=19, sticky="w")
        ctk.CTkLabel(
            top, text="Your files stay on this computer",
            text_color="#84958A", font=ctk.CTkFont(size=10)
        ).grid(row=0, column=1, padx=24, pady=19, sticky="e")

    def _build_pages(self) -> None:
        self.page_frames["Quick Audit"] = self._quick_audit_page()
        self.page_frames["Reports"] = self._reports_page()
        self.page_frames["Capabilities"] = self._capabilities_page()

    def show_page(self, name: str) -> None:
        for frame in self.page_frames.values():
            frame.grid_forget()
        self.page_frames[name].grid(row=1, column=0, sticky="nsew")
        for key, button in self.nav_buttons.items():
            button.configure(fg_color="#294637" if key == name else "transparent")
        self.title(f"{APP_NAME} — {name}")
        if name == "Reports":
            self._refresh_reports()

    # ------------------------------------------------------------------ widgets
    def _scroll_page(self) -> ctk.CTkScrollableFrame:
        return ctk.CTkScrollableFrame(self.main, fg_color="transparent", corner_radius=0)

    def _heading(self, parent: ctk.CTkFrame, eyebrow: str, title: str, description: str) -> None:
        ctk.CTkLabel(
            parent, text=eyebrow.upper(), text_color=GREEN,
            font=ctk.CTkFont(size=9, weight="bold")
        ).pack(anchor="w", padx=30, pady=(26, 6))
        ctk.CTkLabel(
            parent, text=title, text_color=TEXT,
            font=ctk.CTkFont(size=29, weight="bold")
        ).pack(anchor="w", padx=30)
        ctk.CTkLabel(
            parent, text=description, text_color=MUTED,
            font=ctk.CTkFont(size=12), wraplength=940, justify="left"
        ).pack(anchor="w", padx=30, pady=(7, 20))

    def _card(self, parent: ctk.CTkFrame, title: str, subtitle: str = "") -> ctk.CTkFrame:
        card = ctk.CTkFrame(
            parent, fg_color=CARD, corner_radius=10,
            border_width=1, border_color=BORDER
        )
        card.pack(fill="x", padx=30, pady=(0, 14))
        ctk.CTkLabel(
            card, text=title, text_color=TEXT,
            font=ctk.CTkFont(size=14, weight="bold")
        ).pack(anchor="w", padx=17, pady=(14, 2))
        if subtitle:
            ctk.CTkLabel(
                card, text=subtitle, text_color=MUTED,
                font=ctk.CTkFont(size=10), wraplength=900, justify="left"
            ).pack(anchor="w", padx=17, pady=(0, 12))
        return card

    def _button(self, parent: ctk.CTkFrame, label: str, command, width: int = 160) -> ctk.CTkButton:
        return ctk.CTkButton(
            parent, text=label, command=command, width=width, height=37,
            fg_color=GREEN_DARK, hover_color="#347A54", text_color="#FFFFFF",
            font=ctk.CTkFont(size=11, weight="bold"), corner_radius=7
        )

    # ------------------------------------------------------------------ quick audit
    def _quick_audit_page(self) -> ctk.CTkFrame:
        page = self._scroll_page()
        self._heading(
            page, "ONE PROJECT  /  ONE AUDIT", "Audit a trading AI project",
            "Choose the folder that contains your market data and model files. TradeGuard will identify supported files and run the checks it can actually perform."
        )

        folder_card = self._card(
            page, "01  Choose your project folder",
            "Select the main folder for your trading project. Subfolders are scanned automatically; common cache and build folders are skipped."
        )
        row = ctk.CTkFrame(folder_card, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(0, 14))
        self.folder_label = ctk.CTkLabel(
            row, text="No project folder selected", text_color="#A9B8AE",
            font=ctk.CTkFont(size=11), anchor="w"
        )
        self.folder_label.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self._button(row, "Choose folder…", self._choose_project, 145).pack(side="right")

        detected_card = self._card(
            page, "02  Automatic file detection",
            "After choosing a folder, TradeGuard previews the supported files it found. No manual file-by-file upload is needed."
        )
        self.detected_text = ctk.CTkTextbox(
            detected_card, height=145, fg_color="#111914", text_color="#CFDDD2",
            border_width=0, font=ctk.CTkFont(size=10, family="Consolas")
        )
        self.detected_text.pack(fill="x", padx=15, pady=(0, 14))
        self.detected_text.insert("end", "Choose a project folder to detect CSV, ONNX, checkpoint and configuration files.")
        self.detected_text.configure(state="disabled")

        run_card = self._card(
            page, "03  Run the quick audit",
            "One click profiles OHLCV and spread data, checks MTF availability, scans Python/Jupyter source including selected cross-module helper flows, binds row-level checks to an exported training dataset manifest when configured, inspects ONNX, and runs configured execution scenarios. Unsupported checks remain NOT RUN."
        )
        self.run_button = self._button(run_card, "Run Quick Audit", self._start_audit, 190)
        self.run_button.pack(anchor="w", padx=16, pady=(0, 14))
        self.progress_label = ctk.CTkLabel(run_card, text="", text_color=MUTED, font=ctk.CTkFont(size=10))
        self.progress_label.pack(anchor="w", padx=17, pady=(0, 10))

        results_card = self._card(
            page, "04  Audit results",
            "Findings are explained in plain language. Open technical details only when you need them."
        )
        self.results_container = ctk.CTkFrame(results_card, fg_color="transparent")
        self.results_container.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self._render_empty_results()
        return page

    def _choose_project(self) -> None:
        folder = filedialog.askdirectory(title="Choose your trading project folder")
        if not folder:
            return
        self.project_path = Path(folder)
        self.folder_label.configure(text=str(self.project_path), text_color=TEXT)
        self.progress_label.configure(text="Reading project files…")
        self.run_button.configure(state="disabled")
        threading.Thread(target=self._scan_worker, daemon=True).start()

    def _scan_worker(self) -> None:
        try:
            result = scan_project(self.project_path or "")
            self.after(0, lambda: self._show_scan(result))
        except Exception as exc:
            self.after(0, lambda error=str(exc): self._scan_failed(error))

    def _show_scan(self, result: dict[str, Any]) -> None:
        self.project_scan = result
        counts = result.get("counts", {})
        lines = [
            f"PROJECT  {result['project_name']}",
            f"FILES    {result['total_files']} supported file(s) found",
            "",
        ]
        if not result["files"]:
            lines.append("No supported files found. Select a folder containing CSV or ONNX files.")
        else:
            for item in result["files"]:
                lines.append(f"{item['kind']:<25} {item['relative_path']}")
        self._set_text(self.detected_text, "\n".join(lines))
        self.progress_label.configure(text=f"Detected {result['total_files']} supported file(s). Ready to audit.")
        self.run_button.configure(state="normal")

    def _scan_failed(self, error: str) -> None:
        self.progress_label.configure(text="Could not read this project folder.")
        self.run_button.configure(state="normal")
        messagebox.showerror("Project scan failed", error)

    def _start_audit(self) -> None:
        if self.project_path is None or not self.project_path.is_dir():
            messagebox.showinfo("Choose a project", "Choose a project folder before running the audit.")
            return
        self.run_button.configure(state="disabled", text="Auditing…")
        self.progress_label.configure(text="Scanning files and running supported checks. Large CSV files may take longer.")
        self._set_text(self.detected_text, "Quick Audit is running…\nPlease keep TradeGuard open.")
        threading.Thread(target=self._audit_worker, args=(self.project_path,), daemon=True).start()

    def _audit_worker(self, folder: Path) -> None:
        try:
            def on_progress(payload: dict[str, Any]) -> None:
                self.after(0, lambda data=payload: self._update_audit_progress(data))

            audit = run_quick_audit(folder, progress_callback=on_progress)
            self.after(0, lambda: self._audit_complete(audit))
        except Exception as exc:
            self.after(0, lambda error=str(exc): self._audit_failed(error))

    def _update_audit_progress(self, payload: dict[str, Any]) -> None:
        phase = payload.get("phase", "auditing")
        completed = int(payload.get("completed", 0))
        total = int(payload.get("total", 0))
        current = payload.get("current_file")
        if phase == "audit_complete":
            label = "Finalizing report…"
        elif current:
            label = f"Auditing {completed + 1}/{total}: {current}"
        else:
            label = f"Preparing audit… {total} supported file(s)"
        self.progress_label.configure(text=label)

    def _audit_complete(self, audit: dict[str, Any]) -> None:
        try:
            self._save_audit(audit)
        except OSError as exc:
            messagebox.showwarning("Report history", f"Audit completed, but local history could not be saved: {exc}")
        self.current_audit = audit
        self.run_button.configure(state="normal", text="Run Quick Audit")
        self._show_scan(self.project_scan or scan_project(audit["project_path"]))
        self.progress_label.configure(
            text=f"Audit finished · {audit.get('duration_seconds', 0):.1f}s · {audit.get('created_at', '')}"
        )
        self._render_audit(audit)

    def _audit_failed(self, error: str) -> None:
        self.run_button.configure(state="normal", text="Run Quick Audit")
        self.progress_label.configure(text="The audit could not be completed.")
        messagebox.showerror("Audit failed", error)

    def _render_empty_results(self) -> None:
        for child in self.results_container.winfo_children():
            child.destroy()
        ctk.CTkLabel(
            self.results_container,
            text="Your report will appear here after you run Quick Audit.",
            text_color=MUTED, font=ctk.CTkFont(size=11)
        ).pack(anchor="w", padx=8, pady=12)

    def _render_audit(self, audit: dict[str, Any]) -> None:
        for child in self.results_container.winfo_children():
            child.destroy()

        summary = audit.get("summary", {})
        metrics = ctk.CTkFrame(self.results_container, fg_color="transparent")
        metrics.pack(fill="x", pady=(0, 10))
        for column in range(4):
            metrics.grid_columnconfigure(column, weight=1)
        for index, status in enumerate(("PASS", "WARNING", "FAIL", "NOT RUN")):
            tile = ctk.CTkFrame(metrics, fg_color="#17221B", corner_radius=7, border_width=1, border_color=BORDER)
            tile.grid(row=0, column=index, padx=4, sticky="ew")
            ctk.CTkLabel(tile, text=status, text_color=_status_color(status),
                         font=ctk.CTkFont(size=9, weight="bold")).pack(anchor="w", padx=10, pady=(9, 1))
            ctk.CTkLabel(tile, text=str(summary.get(status, 0)), text_color=TEXT,
                         font=ctk.CTkFont(size=22, weight="bold")).pack(anchor="w", padx=10, pady=(0, 8))

        discovery = audit.get("discovery", {})
        ctk.CTkLabel(
            self.results_container,
            text=(f"Files: {discovery.get('files_found', 0)}    ·    "
                  f"OHLCV checked: {discovery.get('ohlcv_files_checked', 0)}    ·    "
                  f"ONNX inspected: {discovery.get('onnx_models_inspected', 0)}    ·    "
                  f"Checkpoints found: {discovery.get('checkpoints_found', 0)}"),
            text_color="#AFC0B4", font=ctk.CTkFont(size=10)
        ).pack(anchor="w", padx=7, pady=(0, 10))

        overall = audit.get("overall_status", "REVIEW")
        headline = {
            "FAIL": "Some issues need attention",
            "WARNING": "Review the warnings below",
            "REVIEW": "Audit complete — review the checks that were not run",
        }.get(overall, "Audit complete")
        ctk.CTkLabel(
            self.results_container, text=headline,
            text_color=_status_color(overall), font=ctk.CTkFont(size=13, weight="bold")
        ).pack(anchor="w", padx=7, pady=(0, 8))

        for item in audit.get("results", []):
            self._result_item(item)

        foot = ctk.CTkFrame(self.results_container, fg_color="#17221B", corner_radius=8)
        foot.pack(fill="x", pady=(10, 7))
        ctk.CTkLabel(
            foot,
            text="Important limits: static data-flow findings are not runtime proof; ONNX smoke tests are not model parity; execution scenarios are not broker fills. Large-file quantiles may be estimated. General file inventory does not hash every file; the optional training manifest hashes its dataset and binds row-level evidence to the same file snapshot. Review every WARNING and NOT RUN result.",
            text_color=MUTED, wraplength=900, justify="left",
            font=ctk.CTkFont(size=10)
        ).pack(anchor="w", padx=12, pady=11)

        actions = ctk.CTkFrame(self.results_container, fg_color="transparent")
        actions.pack(fill="x", pady=(4, 5))
        self._button(actions, "Export JSON report", lambda: self._export_audit(audit), 165).pack(side="left", padx=(0, 8))
        self._button(actions, "Open Audit Reports", lambda: self.show_page("Reports"), 165).pack(side="left")

    def _result_item(self, item: dict[str, Any]) -> None:
        status = item.get("status", "NOT RUN")
        card = ctk.CTkFrame(
            self.results_container, fg_color="#1B2720", corner_radius=8,
            border_width=1, border_color=BORDER
        )
        card.pack(fill="x", pady=4)
        top = ctk.CTkFrame(card, fg_color="transparent")
        top.pack(fill="x", padx=12, pady=(10, 2))
        ctk.CTkLabel(
            top, text=status, text_color=_status_color(status),
            font=ctk.CTkFont(size=9, weight="bold")
        ).pack(side="left")
        ctk.CTkLabel(
            top, text=item.get("check", "Check"), text_color=TEXT,
            font=ctk.CTkFont(size=11, weight="bold")
        ).pack(side="left", padx=(12, 0))
        ctk.CTkLabel(
            card, text=item.get("file", ""), text_color="#90A297",
            font=ctk.CTkFont(size=9)
        ).pack(anchor="w", padx=12, pady=(0, 4))
        ctk.CTkLabel(
            card, text=item.get("summary", ""), text_color="#D1DDD4",
            font=ctk.CTkFont(size=10), justify="left", wraplength=900
        ).pack(anchor="w", padx=12, pady=(0, 8))
        self._button(
            card, "Technical details",
            lambda data=item: self._show_details(data), width=130
        ).pack(anchor="w", padx=12, pady=(0, 10))

    def _show_details(self, item: dict[str, Any]) -> None:
        details = ctk.CTkToplevel(self)
        details.title(f"TradeGuard — {item.get('check', 'Details')}")
        details.geometry("820x600")
        details.configure(fg_color=BG)
        ctk.CTkLabel(
            details, text=f"{item.get('status', 'NOT RUN')}  ·  {item.get('check', '')}",
            text_color=_status_color(item.get("status", "")),
            font=ctk.CTkFont(size=15, weight="bold")
        ).pack(anchor="w", padx=18, pady=(18, 8))
        ctk.CTkLabel(
            details, text=item.get("summary", ""), text_color=MUTED,
            font=ctk.CTkFont(size=11), wraplength=760, justify="left"
        ).pack(anchor="w", padx=18, pady=(0, 12))
        box = ctk.CTkTextbox(details, fg_color="#0E1511", text_color="#D4E0D7",
                             font=ctk.CTkFont(size=10, family="Consolas"))
        box.pack(fill="both", expand=True, padx=18, pady=(0, 18))
        box.insert("end", _json_text({
            "evidence": item.get("evidence", {}),
            "technical_details": item.get("details", {}),
        }))
        box.configure(state="disabled")

    def _export_audit(self, audit: dict[str, Any]) -> None:
        path = filedialog.asksaveasfilename(
            title="Export TradeGuard audit report",
            defaultextension=".json",
            initialfile=f"tradeguard-{audit.get('project_name', 'audit')}-audit.json",
            filetypes=[("JSON report", "*.json")],
        )
        if path:
            Path(path).write_text(_json_text(audit), encoding="utf-8")
            messagebox.showinfo("Report exported", f"Report saved to:\n{path}")

    # ------------------------------------------------------------------ reports
    def _reports_page(self) -> ctk.CTkFrame:
        page = self._scroll_page()
        self._heading(
            page, "LOCAL HISTORY", "Audit Reports",
            "Reports are stored on this computer, so they remain available after TradeGuard is closed."
        )
        controls = self._card(page, "Saved audit sessions")
        self.history_list = ctk.CTkScrollableFrame(controls, height=360, fg_color="#111914", corner_radius=8)
        self.history_list.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        actions = ctk.CTkFrame(controls, fg_color="transparent")
        actions.pack(fill="x", padx=14, pady=(0, 14))
        self._button(actions, "Refresh", self._refresh_reports, 100).pack(side="left", padx=(0, 8))
        self._button(actions, "Export selected JSON", self._export_selected_report, 170).pack(side="left")
        self.history_detail = ctk.CTkTextbox(page, height=260, fg_color="#111914", text_color="#D4E0D7",
                                             font=ctk.CTkFont(size=10, family="Consolas"))
        self.history_detail.pack(fill="both", expand=True, padx=30, pady=(0, 18))
        self._refresh_reports()
        return page

    def _refresh_reports(self) -> None:
        if not hasattr(self, "history_list"):
            return
        for child in self.history_list.winfo_children():
            child.destroy()
        if not self.records:
            ctk.CTkLabel(self.history_list, text="No audit reports saved yet.", text_color=MUTED).pack(
                anchor="w", padx=12, pady=12
            )
            self._set_text(self.history_detail, "Run a Quick Audit to create your first report.")
            return

        for index, item in enumerate(self.records):
            status = item.get("overall_status", "REVIEW")
            button = ctk.CTkButton(
                self.history_list,
                text=f"{item.get('created_at', '')}   ·   {item.get('project_name', 'Project')}   ·   {status}",
                anchor="w", fg_color="#1B2820", hover_color="#2A4032",
                text_color=_status_color(status), height=38,
                command=lambda i=index: self._show_history_item(i)
            )
            button.pack(fill="x", padx=7, pady=4)
        self._show_history_item(0)

    def _show_history_item(self, index: int) -> None:
        if index < 0 or index >= len(self.records):
            return
        self.selected_report_index = index
        self._set_text(self.history_detail, _json_text(self.records[index]))

    def _export_selected_report(self) -> None:
        index = getattr(self, "selected_report_index", None)
        if index is None or not self.records:
            messagebox.showinfo("No report selected", "There is no saved report to export.")
            return
        self._export_audit(self.records[index])

    def _set_text(self, widget: ctk.CTkTextbox, content: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", content)
        widget.configure(state="disabled")

    # ------------------------------------------------------------------ help
    def _capabilities_page(self) -> ctk.CTkFrame:
        page = self._scroll_page()
        self._heading(
            page, "WHAT IS AUTOMATED", "What TradeGuard checks",
            "TradeGuard reports only the checks supported by the files and assumptions provided."
        )
        sections = [
            ("Automatic checks", [
                "OHLCV structure: chunked validation of candle ranges, missing/non-numeric values, exact duplicate timestamps and timestamp order.",
                "Large CSV files: processed in bounded chunks; exact duplicate timestamp detection uses a temporary disk-backed index.",
                "Common timeframe interval gaps: shown as warnings because market sessions may contain valid breaks.",
                "MTF timestamp availability: chunked check for source timestamps later than a supplied decision timestamp.",
                "ONNX validation: structural checker plus a bounded synthetic zero-input runtime smoke test when the model has supported static input shapes.",
                "Dataset profiling: exact row counts, extrema and means; bounded deterministic samples for median and spread quantiles on large files.",
                "Audit evidence: run ID, timestamps, runtime versions, source file sizes and modification times, configured limits, and per-check technical details.",
                "Python AST analysis: parses Python modules without executing them and identifies scaler fitting before splits, fit on non-train inputs, and non-temporal splitters.",
                "Notebook analysis: scans Jupyter code cells in notebook order, maps findings to cell/line, and never executes notebook code.",
                "Feature data flow: traces selected train-split outputs through direct assignments and feature transforms; interprocedural summaries follow selected provenance through helper parameters, returns and project-local imports.",
                "Actual row-level temporal audit: reads the configured split column in CSV chunks; checks split labels, timestamp ranges, duplicate row IDs, row-ID digests, label-end/horizon windows, purge and configured embargo gaps.",
                "Training dataset manifest: optional training-pipeline export with SHA-256, ordered schema, row counts and per-split row-ID digests; Quick Audit verifies the manifest against the exact row-audited file snapshot.",
                "Declared split metadata: validates configured train/validation/test date boundaries, but is not a substitute for actual row-level validation.",
                "Execution scenarios: optional round-trip simulations from tradeguard_audit.json using explicit bid/ask, lots, contract size, slippage, commission and swap assumptions.",
            ]),
            ("Needs additional inputs or future work", [
                "AST, notebook and interprocedural scanning is static analysis: it does not execute code, resolve dynamic dispatch or prove runtime tensor contents. No findings are NOT RUN, not a proof of safety.",
                "Manifest binding proves the manifest matches the row-audited CSV bytes, schema, counts and row identities; the training pipeline must export it from the exact path passed to its loader. It does not independently observe arbitrary runtime file reads or scaler inputs.",
                "PyTorch-to-ONNX-to-MT5 parity needs identical reference tensors and outputs from each runtime.",
                "Execution scenario checks are simplified estimates and need realistic broker specifications and quote data; they are not tick-level execution replay.",
                "SHA-256 is not computed for every discovered file by default. The explicit dataset-manifest workflow hashes the training CSV and verifies that it remained stable during row-level audit.",
                "PyTorch checkpoint architecture and weight validation is not automated in this release.",
            ]),
            ("Privacy", [
                "Selected project files are processed locally; they are not uploaded to a TradeGuard server.",
                "Reports are stored locally in the user's .tradeguard/reports folder.",
                "No broker credentials are required and the app does not place trades.",
            ]),
        ]
        for title, lines in sections:
            card = self._card(page, title)
            for line in lines:
                ctk.CTkLabel(
                    card, text=f"•  {line}", text_color="#D0DCD3",
                    font=ctk.CTkFont(size=11), wraplength=920, justify="left"
                ).pack(anchor="w", padx=17, pady=(0, 8))
            ctk.CTkFrame(card, height=5, fg_color="transparent").pack()
        return page


def main() -> None:
    app = TradeGuardDesktop()
    app.mainloop()


if __name__ == "__main__":
    main()
