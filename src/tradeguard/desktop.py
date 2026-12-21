"""Native TradeGuard Studio desktop application.

This application processes selected market-data and model files locally.
"""
from __future__ import annotations

import html
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import customtkinter as ctk
import pandas as pd
from tkinter import filedialog, messagebox

from tradeguard.data import validate_mtf_alignment, validate_ohlcv
from tradeguard.execution import ExecutionConfig, Quote, simulate_round_trip
from tradeguard.onnx_tools import inspect_onnx

APP_NAME = "TradeGuard Studio"
APP_VERSION = "0.2.0"
ACCENT = "#4C9A78"
PANEL = "#202A25"
MUTED = "#9BAAA1"
REPORT_DIR = Path.home() / ".tradeguard" / "reports"
REPORT_FILE = REPORT_DIR / "history.json"


def _guess(columns: list[str], candidates: tuple[str, ...], fallback: str | None = None) -> str:
    lookup = {str(column).lower(): column for column in columns}
    return next((lookup[key] for key in candidates if key in lookup), fallback or (columns[0] if columns else ""))


def _safe_json(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False, default=str)


class TradeGuardDesktop(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"{APP_NAME} {APP_VERSION}")
        self.geometry("1240x820")
        self.minsize(1040, 680)
        self.configure(fg_color="#141A17")
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("green")

        self.records: list[dict[str, Any]] = self._load_records()
        self.current_report: dict[str, Any] | None = None
        self.pages: dict[str, ctk.CTkFrame] = {}

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        self.content = ctk.CTkFrame(self, fg_color="#171F1B", corner_radius=0)
        self.content.grid(row=0, column=1, sticky="nsew")
        self.content.grid_rowconfigure(1, weight=1)
        self.content.grid_columnconfigure(0, weight=1)
        self._build_header()
        self._build_pages()
        self.show_page("Overview")
        self.protocol("WM_DELETE_WINDOW", self.destroy)

    def _load_records(self) -> list[dict[str, Any]]:
        try:
            if REPORT_FILE.exists():
                content = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
                return content if isinstance(content, list) else []
        except (OSError, json.JSONDecodeError):
            pass
        return []

    def _save_records(self) -> None:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_FILE.write_text(_safe_json(self.records[-100:]), encoding="utf-8")

    def _record(self, title: str, payload: dict[str, Any], status: str) -> None:
        item = {
            "title": title,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": status,
            "payload": payload,
        }
        self.records.insert(0, item)
        self.records = self.records[:100]
        self.current_report = item
        try:
            self._save_records()
        except OSError as exc:
            messagebox.showwarning("Report history", f"The check completed, but history could not be saved: {exc}")

    def _build_sidebar(self) -> None:
        side = ctk.CTkFrame(self, width=230, corner_radius=0, fg_color="#101713")
        side.grid(row=0, column=0, sticky="nsew")
        side.grid_propagate(False)
        side.grid_rowconfigure(8, weight=1)
        ctk.CTkLabel(side, text="TRADEGUARD", font=ctk.CTkFont(size=23, weight="bold"),
                     text_color="#E7F0EA").grid(row=0, column=0, padx=22, pady=(28, 2), sticky="w")
        ctk.CTkLabel(side, text="STUDIO  /  TRADING SYSTEMS", font=ctk.CTkFont(size=10, weight="bold"),
                     text_color="#86A392").grid(row=1, column=0, padx=23, pady=(0, 30), sticky="w")
        self.nav_buttons: dict[str, ctk.CTkButton] = {}
        nav_items = [
            ("Overview", "Overview"),
            ("Data Integrity", "Data Integrity"),
            ("ONNX Inspector", "ONNX Inspector"),
            ("Execution Simulator", "Execution Simulator"),
            ("Audit Reports", "Audit Reports"),
        ]
        for index, (name, label) in enumerate(nav_items, start=2):
            button = ctk.CTkButton(
                side, text=label, anchor="w", height=43, corner_radius=7,
                fg_color="transparent", hover_color="#26372E",
                text_color="#D8E3DC", font=ctk.CTkFont(size=13, weight="bold"),
                command=lambda page=name: self.show_page(page)
            )
            button.grid(row=index, column=0, padx=13, pady=4, sticky="ew")
            self.nav_buttons[name] = button
        ctk.CTkFrame(side, height=1, fg_color="#2A3830").grid(row=7, column=0, padx=16, pady=18, sticky="ew")
        support = ctk.CTkFrame(side, fg_color="#1B2821", corner_radius=9)
        support.grid(row=9, column=0, padx=13, pady=16, sticky="ew")
        ctk.CTkLabel(support, text="SUPPORT THE PROJECT", text_color="#9CAF9F",
                     font=ctk.CTkFont(size=9, weight="bold")).pack(anchor="w", padx=12, pady=(12, 3))
        ctk.CTkLabel(support, text="Traktir kopi ☕", text_color="#F2F5F2",
                     font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=12)
        ctk.CTkLabel(support, text="DANA  085947305271", text_color="#B5C7BA",
                     font=ctk.CTkFont(size=11)).pack(anchor="w", padx=12, pady=(4, 12))
        ctk.CTkLabel(side, text=f"Open source  ·  MIT  ·  v{APP_VERSION}",
                     text_color="#74857A", font=ctk.CTkFont(size=10)).grid(row=10, column=0, padx=16, pady=(0, 14))

    def _build_header(self) -> None:
        bar = ctk.CTkFrame(self.content, fg_color="#1B2420", corner_radius=0, height=64)
        bar.grid(row=0, column=0, sticky="ew")
        bar.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(bar, text="LOCAL WORKSPACE", text_color="#91A398",
                     font=ctk.CTkFont(size=10, weight="bold")).grid(row=0, column=0, padx=28, pady=21, sticky="w")
        ctk.CTkLabel(bar, text="Files stay on this computer  ·  No broker connection",
                     text_color="#87968D", font=ctk.CTkFont(size=10)).grid(row=0, column=1, padx=25, pady=21, sticky="e")

    def _build_pages(self) -> None:
        self.pages["Overview"] = self._overview_page()
        self.pages["Data Integrity"] = self._data_page()
        self.pages["ONNX Inspector"] = self._onnx_page()
        self.pages["Execution Simulator"] = self._execution_page()
        self.pages["Audit Reports"] = self._reports_page()

    def _page_frame(self) -> ctk.CTkScrollableFrame:
        return ctk.CTkScrollableFrame(self.content, fg_color="transparent", corner_radius=0)
    
    def _title(self, page: ctk.CTkFrame, eyebrow: str, title: str, description: str) -> None:
        ctk.CTkLabel(page, text=eyebrow.upper(), text_color="#79B493",
                     font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w", padx=28, pady=(27, 7))
        ctk.CTkLabel(page, text=title, text_color="#F0F5F1",
                     font=ctk.CTkFont(size=29, weight="bold")).pack(anchor="w", padx=28)
        ctk.CTkLabel(page, text=description, text_color=MUTED,
                     font=ctk.CTkFont(size=12), wraplength=900, justify="left").pack(anchor="w", padx=28, pady=(7, 20))

    def _card(self, parent: ctk.CTkFrame, title: str, note: str = "") -> ctk.CTkFrame:
        card = ctk.CTkFrame(parent, fg_color=PANEL, corner_radius=10, border_width=1, border_color="#2B3931")
        card.pack(fill="x", padx=28, pady=(0, 15))
        ctk.CTkLabel(card, text=title, text_color="#E8F0EA",
                     font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=18, pady=(15, 2))
        if note:
            ctk.CTkLabel(card, text=note, text_color=MUTED, font=ctk.CTkFont(size=11),
                         wraplength=860, justify="left").pack(anchor="w", padx=18, pady=(0, 12))
        return card

    def _button(self, parent: ctk.CTkFrame, text: str, command, *, width: int = 180) -> ctk.CTkButton:
        button = ctk.CTkButton(parent, text=text, command=command, width=width, height=36,
                               fg_color=ACCENT, hover_color="#3C8062", text_color="#FFFFFF",
                               font=ctk.CTkFont(size=12, weight="bold"), corner_radius=6)
        return button

    def show_page(self, name: str) -> None:
        for page in self.pages.values():
            page.grid_forget()
        self.pages[name].grid(row=1, column=0, sticky="nsew")
        for key, button in self.nav_buttons.items():
            button.configure(fg_color="#294637" if key == name else "transparent")
        self.title(f"{APP_NAME} — {name}")

    def _overview_page(self) -> ctk.CTkFrame:
        page = self._page_frame()
        self._title(page, "Trading systems verification", "TradeGuard Studio",
                    "Inspect market data, review ONNX models and estimate execution costs — without writing commands.")
        grid = ctk.CTkFrame(page, fg_color="transparent")
        grid.pack(fill="x", padx=28, pady=(0, 14))
        for column in range(2):
            grid.grid_columnconfigure(column, weight=1)
        items = [
            ("01  /  DATA INTEGRITY", "Check OHLCV candles and multi-timeframe data availability.", "Data Integrity"),
            ("02  /  ONNX INSPECTOR", "Inspect model inputs, outputs, tensor shapes and opsets.", "ONNX Inspector"),
            ("03  /  EXECUTION COSTS", "Estimate bid/ask, slippage, commission and swap effects.", "Execution Simulator"),
            ("04  /  AUDIT REPORTS", "Review previous checks and export reports.", "Audit Reports"),
        ]
        for i, (title, description, target) in enumerate(items):
            card = ctk.CTkFrame(grid, fg_color=PANEL, corner_radius=9, border_width=1, border_color="#2B3931")
            card.grid(row=i // 2, column=i % 2, padx=5, pady=5, sticky="nsew")
            ctk.CTkLabel(card, text=title, text_color="#83C29A",
                         font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w", padx=16, pady=(16, 5))
            ctk.CTkLabel(card, text=description, text_color="#D9E4DC", wraplength=370,
                         justify="left", font=ctk.CTkFont(size=12)).pack(anchor="w", padx=16, pady=(0, 13))
            ctk.CTkButton(card, text="Open workspace  →", anchor="w", fg_color="#2A4436",
                          hover_color="#365744", command=lambda p=target: self.show_page(p)).pack(
                              anchor="w", padx=16, pady=(0, 15))
        card = self._card(page, "A transparent validation workspace",
                          "TradeGuard is a local validation toolkit. It is not a trading bot, does not connect to a broker, and does not promise profitable trading results.")
        ctk.CTkLabel(card, text=f"Checks saved on this computer: {len(self.records)}",
                     text_color="#B8C9BE", font=ctk.CTkFont(size=12)).pack(anchor="w", padx=18, pady=(0, 16))
        return page

    def _data_page(self) -> ctk.CTkFrame:
        page = self._page_frame()
        self._title(page, "Workspace  /  01", "Data Integrity",
                    "Check candle quality and confirm timeframe features were available at the decision timestamp.")
        tabs = ctk.CTkTabview(page, fg_color=PANEL, segmented_button_selected_color=ACCENT)
        tabs.pack(fill="both", expand=True, padx=28, pady=(0, 20))
        tabs.add("OHLCV audit")
        tabs.add("MTF availability")
        self._build_ohlcv_tab(tabs.tab("OHLCV audit"))
        self._build_mtf_tab(tabs.tab("MTF availability"))
        return page

    def _csv_file_row(self, parent: ctk.CTkFrame, var: ctk.StringVar, on_browse) -> None:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=(8, 12))
        ctk.CTkEntry(row, textvariable=var, placeholder_text="Choose a CSV file…", height=34).pack(
            side="left", fill="x", expand=True, padx=(0, 8))
        ctk.CTkButton(row, text="Browse…", width=100, height=34, command=on_browse).pack(side="right")

    def _build_ohlcv_tab(self, parent: ctk.CTkFrame) -> None:
        self.ohlcv_path = ctk.StringVar()
        self.ohlcv_frame: pd.DataFrame | None = None
        self.ohlcv_columns: list[str] = []
        self.ohlcv_combos: dict[str, ctk.CTkComboBox] = {}
        self._csv_file_row(parent, self.ohlcv_path, self._browse_ohlcv)
        mapping = ctk.CTkFrame(parent, fg_color="#19231E", corner_radius=8)
        mapping.pack(fill="x", padx=14, pady=(0, 12))
        fields = ["Timestamp", "Open", "High", "Low", "Close", "Volume"]
        for index, field in enumerate(fields):
            r, col = divmod(index, 3)
            wrapper = ctk.CTkFrame(mapping, fg_color="transparent")
            wrapper.grid(row=r, column=col, padx=10, pady=9, sticky="ew")
            ctk.CTkLabel(wrapper, text=field, text_color="#B8C9BE",
                         font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w")
            combo = ctk.CTkComboBox(wrapper, values=["Choose file first"], width=200, height=32)
            combo.pack(fill="x", pady=(4, 0))
            self.ohlcv_combos[field] = combo
        for col in range(3):
            mapping.grid_columnconfigure(col, weight=1)
        interval_row = ctk.CTkFrame(parent, fg_color="transparent")
        interval_row.pack(fill="x", padx=14, pady=(0, 8))
        ctk.CTkLabel(interval_row, text="Expected timeframe", text_color="#B8C9BE").pack(side="left", padx=(0, 12))
        self.ohlcv_interval = ctk.CTkComboBox(interval_row, values=["Do not check", "1min", "5min", "15min", "30min", "1h", "4h", "1d"], width=150)
        self.ohlcv_interval.set("1min")
        self.ohlcv_interval.pack(side="left")
        self._button(parent, "Run OHLCV audit", self._run_ohlcv).pack(anchor="w", padx=14, pady=(3, 10))
        self.ohlcv_result = ctk.CTkTextbox(parent, height=210, fg_color="#111915", text_color="#DBE7DE", font=ctk.CTkFont(size=11, family="Consolas"))
        self.ohlcv_result.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        self.ohlcv_result.insert("end", "Choose a CSV file, confirm its column mapping, then run the audit.\n")
        self.ohlcv_result.configure(state="disabled")

    def _browse_ohlcv(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            frame = pd.read_csv(path)
            if frame.empty or len(frame.columns) == 0:
                raise ValueError("The selected CSV has no rows or columns.")
            self.ohlcv_path.set(path)
            self.ohlcv_frame = frame
            self.ohlcv_columns = [str(c) for c in frame.columns]
            choices = {
                "Timestamp": ("time", "timestamp", "datetime", "date"),
                "Open": ("open", "o"), "High": ("high", "h"),
                "Low": ("low", "l"), "Close": ("close", "c"),
                "Volume": ("volume", "tick_volume", "real_volume"),
            }
            for field, combo in self.ohlcv_combos.items():
                values = (["(none)"] + self.ohlcv_columns) if field == "Volume" else self.ohlcv_columns
                combo.configure(values=values)
                guess = _guess(self.ohlcv_columns, choices[field])
                combo.set("(none)" if field == "Volume" and "volume" not in str(guess).lower() else (guess if guess else self.ohlcv_columns[0]))
            self._set_text(self.ohlcv_result, f"Loaded {Path(path).name}\nRows: {len(frame):,}\nColumns: {', '.join(self.ohlcv_columns)}\n\nPreview:\n{frame.head(5).to_string(index=False)}")
        except Exception as exc:
            messagebox.showerror("Could not read CSV", str(exc))

    def _run_ohlcv(self) -> None:
        if self.ohlcv_frame is None:
            messagebox.showinfo("Choose a file", "Browse for an OHLCV CSV file first.")
            return
        try:
            selected = {field: combo.get() for field, combo in self.ohlcv_combos.items()}
            interval = self.ohlcv_interval.get()
            result = validate_ohlcv(
                self.ohlcv_frame,
                timestamp_col=selected["Timestamp"], open_col=selected["Open"],
                high_col=selected["High"], low_col=selected["Low"],
                close_col=selected["Close"], volume_col=None if selected["Volume"] == "(none)" else selected["Volume"],
                expected_interval=None if interval == "Do not check" else interval,
            )
            payload = result.to_dict()
            status = "FAIL" if result.errors else ("WARNING" if result.warnings else "PASS")
            self._record(f"OHLCV audit — {Path(self.ohlcv_path.get()).name}", payload, status)
            lines = [f"RESULT: {status}", f"ROWS: {result.rows:,}", "", "METRICS", _safe_json(result.metrics)]
            if result.errors:
                lines += ["", "ERRORS", *[f"• {x}" for x in result.errors]]
            if result.warnings:
                lines += ["", "WARNINGS", *[f"• {x}" for x in result.warnings]]
            if not result.errors and not result.warnings:
                lines += ["", "No issue was found by the selected checks."]
            self._set_text(self.ohlcv_result, "\n".join(lines))
        except Exception as exc:
            messagebox.showerror("Audit failed", str(exc))

    def _build_mtf_tab(self, parent: ctk.CTkFrame) -> None:
        self.mtf_path = ctk.StringVar()
        self.mtf_frame: pd.DataFrame | None = None
        self._csv_file_row(parent, self.mtf_path, self._browse_mtf)
        body = ctk.CTkFrame(parent, fg_color="#19231E", corner_radius=8)
        body.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        ctk.CTkLabel(body, text="Decision timestamp column", text_color="#B8C9BE").pack(anchor="w", padx=12, pady=(12, 4))
        self.mtf_decision = ctk.CTkComboBox(body, values=["Choose file first"], width=340)
        self.mtf_decision.pack(anchor="w", padx=12, pady=(0, 12))
        ctk.CTkLabel(body, text="Source availability timestamp columns (select one or more)",
                     text_color="#B8C9BE").pack(anchor="w", padx=12, pady=(0, 4))
        import tkinter as tk
        self.mtf_sources = tk.Listbox(body, selectmode=tk.EXTENDED, height=8, bg="#111915", fg="#E0E9E3",
                                      selectbackground="#31664B", relief="flat", highlightthickness=1,
                                      highlightbackground="#35483B", font=("Segoe UI", 10))
        self.mtf_sources.pack(fill="x", padx=12, pady=(0, 10))
        ctk.CTkLabel(body, text="Each source timestamp must represent when its feature became available, normally candle close — not candle open.",
                     text_color=MUTED, wraplength=800, justify="left").pack(anchor="w", padx=12, pady=(0, 12))
        self._button(parent, "Run MTF availability check", self._run_mtf).pack(anchor="w", padx=14, pady=(0, 10))
        self.mtf_result = ctk.CTkTextbox(parent, height=175, fg_color="#111915", text_color="#DBE7DE", font=ctk.CTkFont(size=11, family="Consolas"))
        self.mtf_result.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        self.mtf_result.insert("end", "Upload an aligned MTF CSV and choose the decision/source availability columns.\n")
        self.mtf_result.configure(state="disabled")

    def _browse_mtf(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            frame = pd.read_csv(path)
            if frame.empty or len(frame.columns) == 0:
                raise ValueError("The selected CSV has no rows or columns.")
            self.mtf_path.set(path)
            self.mtf_frame = frame
            columns = [str(c) for c in frame.columns]
            self.mtf_decision.configure(values=columns)
            self.mtf_decision.set(_guess(columns, ("decision_time", "decision_timestamp", "time", "timestamp")))
            self.mtf_sources.delete(0, "end")
            for column in columns:
                if column != self.mtf_decision.get():
                    self.mtf_sources.insert("end", column)
                    if any(token in column.lower() for token in ("available", "close_time", "timestamp", "_time")):
                        self.mtf_sources.selection_set("end")
            self._set_text(self.mtf_result, f"Loaded {Path(path).name}\nRows: {len(frame):,}\nColumns: {', '.join(columns)}")
        except Exception as exc:
            messagebox.showerror("Could not read CSV", str(exc))

    def _run_mtf(self) -> None:
        if self.mtf_frame is None:
            messagebox.showinfo("Choose a file", "Browse for an aligned MTF CSV first.")
            return
        indexes = self.mtf_sources.curselection()
        sources = [self.mtf_sources.get(i) for i in indexes]
        if not sources:
            messagebox.showinfo("Select columns", "Select at least one source availability timestamp column.")
            return
        try:
            result = validate_mtf_alignment(self.mtf_frame, decision_time_col=self.mtf_decision.get(), source_time_cols=sources)
            payload = result.to_dict()
            status = "PASS" if result.passed else "FAIL"
            self._record(f"MTF availability — {Path(self.mtf_path.get()).name}", payload, status)
            self._set_text(self.mtf_result, f"RESULT: {status}\nROWS: {result.rows:,}\n\n{_safe_json(payload)}")
        except Exception as exc:
            messagebox.showerror("MTF audit failed", str(exc))

    def _onnx_page(self) -> ctk.CTkFrame:
        page = self._page_frame()
        self._title(page, "Workspace  /  02", "ONNX Inspector",
                    "Inspect an exported model graph, its input/output tensors and opset imports. This does not prove runtime parity with MT5.")
        card = self._card(page, "Open an ONNX model", "The model file is read locally. No file is uploaded to a TradeGuard server.")
        row = ctk.CTkFrame(card, fg_color="transparent")
        row.pack(fill="x", padx=15, pady=(0, 12))
        self.onnx_path = ctk.StringVar()
        ctk.CTkEntry(row, textvariable=self.onnx_path, placeholder_text="Choose a .onnx model…").pack(side="left", fill="x", expand=True, padx=(0, 8))
        ctk.CTkButton(row, text="Browse…", width=100, command=self._browse_onnx).pack(side="right")
        self._button(card, "Inspect model", self._run_onnx).pack(anchor="w", padx=15, pady=(0, 12))
        self.onnx_result = ctk.CTkTextbox(page, height=460, fg_color="#111915", text_color="#DBE7DE",
                                          font=ctk.CTkFont(size=11, family="Consolas"))
        self.onnx_result.pack(fill="both", expand=True, padx=28, pady=(0, 15))
        self.onnx_result.insert("end", "Choose an ONNX file, then select Inspect model.\n")
        self.onnx_result.configure(state="disabled")
        return page

    def _browse_onnx(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("ONNX model", "*.onnx"), ("All files", "*.*")])
        if path:
            self.onnx_path.set(path)

    def _run_onnx(self) -> None:
        path = self.onnx_path.get().strip()
        if not path or not Path(path).is_file():
            messagebox.showinfo("Choose a model", "Select an existing ONNX model file first.")
            return
        try:
            info = inspect_onnx(path)
            self._record(f"ONNX inspection — {Path(path).name}", info, "PASS")
            self._set_text(self.onnx_result, f"MODEL: {Path(path).name}\nRESULT: GRAPH CHECK PASSED\n\n{_safe_json(info)}")
        except Exception as exc:
            self._set_text(self.onnx_result, f"INSPECTION FAILED\n\n{exc}")
            messagebox.showerror("ONNX inspection failed", f"{exc}\n\nCheck that the file is a valid ONNX model.")

    def _execution_page(self) -> ctk.CTkFrame:
        page = self._page_frame()
        self._title(page, "Workspace  /  03", "Execution Simulator",
                    "Estimate one round trip using quoted bid/ask prices and explicit cost assumptions. This is not a tick-level broker simulator.")
        card = self._card(page, "Trade parameters", "Use the contract size and commission model specified by your broker.")
        grid = ctk.CTkFrame(card, fg_color="transparent")
        grid.pack(fill="x", padx=15, pady=(0, 10))
        grid.grid_columnconfigure((0, 1, 2), weight=1)
        self.exec_vars: dict[str, ctk.StringVar] = {}
        fields = [
            ("Position side", "side", "long", ["long", "short"]),
            ("Lots", "lots", "0.01", None),
            ("Contract size", "contract", "100", None),
            ("Entry bid", "entry_bid", "2000.00", None),
            ("Entry ask", "entry_ask", "2000.20", None),
            ("Exit bid", "exit_bid", "2001.00", None),
            ("Exit ask", "exit_ask", "2001.20", None),
            ("Slippage (price)", "slippage", "0.05", None),
            ("Commission / lot / side", "commission", "3.50", None),
            ("Swap (signed cash)", "swap", "0", None),
        ]
        for i, (label, key, default, choices) in enumerate(fields):
            r, col = divmod(i, 3)
            cell = ctk.CTkFrame(grid, fg_color="transparent")
            cell.grid(row=r, column=col, sticky="ew", padx=6, pady=7)
            ctk.CTkLabel(cell, text=label, text_color="#B8C9BE",
                         font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w")
            var = ctk.StringVar(value=default)
            self.exec_vars[key] = var
            if choices:
                widget = ctk.CTkComboBox(cell, variable=var, values=choices, height=34)
            else:
                widget = ctk.CTkEntry(cell, textvariable=var, height=34)
            widget.pack(fill="x", pady=(4, 0))
        self._button(card, "Calculate round trip", self._calculate_execution).pack(anchor="w", padx=15, pady=(5, 14))
        self.exec_result = ctk.CTkTextbox(page, height=230, fg_color="#111915", text_color="#DBE7DE", font=ctk.CTkFont(size=11, family="Consolas"))
        self.exec_result.pack(fill="both", expand=True, padx=28, pady=(0, 15))
        self.exec_result.insert("end", "Enter quotes and costs, then calculate the estimate.\n")
        self.exec_result.configure(state="disabled")
        return page

    def _calculate_execution(self) -> None:
        try:
            v = {key: value.get().strip() for key, value in self.exec_vars.items()}
            result = simulate_round_trip(
                v["side"], Quote(float(v["entry_bid"]), float(v["entry_ask"])),
                Quote(float(v["exit_bid"]), float(v["exit_ask"])), lots=float(v["lots"]),
                config=ExecutionConfig(
                    slippage_price=float(v["slippage"]),
                    commission_per_lot_per_side=float(v["commission"]),
                    contract_size=float(v["contract"]), swap=float(v["swap"]),
                ),
            )
            payload = result.to_dict()
            status = "POSITIVE ESTIMATE" if result.net_pnl >= 0 else "NEGATIVE ESTIMATE"
            self._record(f"Execution estimate — {v['side'].upper()} {v['lots']} lot", payload, status)
            self._set_text(self.exec_result, f"{status}\n\nGROSS PNL: {result.gross_pnl:,.4f}\nCOMMISSION: {result.total_commission:,.4f}\nSWAP: {result.swap:,.4f}\nNET PNL ESTIMATE: {result.net_pnl:,.4f}\n\nDETAILS\n{_safe_json(payload)}\n\nCheck broker units, tick value, account currency and contract size before relying on this estimate.")
        except (ValueError, TypeError) as exc:
            messagebox.showerror("Cannot calculate", f"Check the entered values.\n\n{exc}")

    def _reports_page(self) -> ctk.CTkFrame:
        page = self._page_frame()
        self._title(page, "Workspace  /  04", "Audit Reports",
                    "Review checks saved on this computer. History remains available after closing the app.")
        controls = ctk.CTkFrame(page, fg_color="transparent")
        controls.pack(fill="x", padx=28, pady=(0, 12))
        self._button(controls, "Refresh history", self._refresh_reports, width=140).pack(side="left", padx=(0, 8))
        self._button(controls, "Export all JSON", self._export_all, width=140).pack(side="left")
        self.report_list = ctk.CTkTextbox(page, height=500, fg_color="#111915", text_color="#DBE7DE", font=ctk.CTkFont(size=11, family="Consolas"))
        self.report_list.pack(fill="both", expand=True, padx=28, pady=(0, 12))
        self._refresh_reports()
        return page

    def _refresh_reports(self) -> None:
        if not hasattr(self, "report_list"):
            return
        lines = []
        for index, item in enumerate(self.records):
            lines.append(f"[{index + 1}] {item['created_at']}  |  {item['status']}\n    {item['title']}")
        if not lines:
            lines = ["No saved reports yet. Run a check in another workspace first."]
        self._set_text(self.report_list, "\n\n".join(lines))
        if self.current_report:
            self.current_report = self.records[0] if self.records else None

    def _export_all(self) -> None:
        if not self.records:
            messagebox.showinfo("No reports", "There are no saved reports to export yet.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")], initialfile="tradeguard-audit-history.json")
        if path:
            Path(path).write_text(_safe_json(self.records), encoding="utf-8")
            messagebox.showinfo("Export complete", f"Report history saved to:\n{path}")

    def _set_text(self, widget: ctk.CTkTextbox, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", text)
        widget.configure(state="disabled")

    def _show_error(self, title: str, exc: Exception) -> None:
        messagebox.showerror(title, str(exc))


def main() -> None:
    app = TradeGuardDesktop()
    app.mainloop()


if __name__ == "__main__":
    main()
