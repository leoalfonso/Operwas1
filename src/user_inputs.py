# -*- coding: utf-8 -*-
"""Load user-defined parameters from the Excel workbook used by Operwas.

All variables created in this module become importable project-wide through
``import src.user_inputs as usin``.
"""

from __future__ import annotations

import ast

from openpyxl import load_workbook

from src.inputs import *


def _safe_eval_list(value, default_val):
    """Parse a list-like Excel cell safely, returning a default on failure."""
    try:
        parsed = ast.literal_eval(str(value))
        return parsed if isinstance(parsed, list) else default_val
    except (SyntaxError, ValueError):
        return default_val


try:
    workbook = load_workbook(path_user_inputs, data_only=True, read_only=True)
    _sheet = workbook['Sheet1']
    class _SheetAdapter:
        def cell(self, row, column):
            return _sheet.cell(row=row+1, column=column+1)
    worksheet = _SheetAdapter()
except FileNotFoundError as exc:
    raise FileNotFoundError(
        f"User input Excel file not found at: {path_user_inputs}"
    ) from exc
except Exception as exc:
    raise RuntimeError(
        f"Could not read the Operwas Excel inputs at: {path_user_inputs}"
    ) from exc

num_locations = int(worksheet.cell(2, 4).value)
total_population = float(worksheet.cell(3, 4).value)
population_catchment = float(worksheet.cell(3, 4).value)

water_consumption = _safe_eval_list(worksheet.cell(4, 4).value, [0.06])
losses_infiltration = float(worksheet.cell(5, 4).value)
coef_peak = float(worksheet.cell(6, 4).value)
inhabit_per_household = float(worksheet.cell(7, 4).value)

losses_distribution = _safe_eval_list(worksheet.cell(8, 4).value, [0.2])
losses_transmission = _safe_eval_list(worksheet.cell(9, 4).value, [0.15])
collection_efficiency = _safe_eval_list(worksheet.cell(10, 4).value, [0.5])
urb_irrig_use_coef = float(worksheet.cell(11, 4).value)

area_usage_cas = float(worksheet.cell(13, 4).value)
area_usage_mbr = float(worksheet.cell(14, 4).value)
irr_oper_agr = float(worksheet.cell(15, 4).value)
irr_oper_urb = float(worksheet.cell(16, 4).value)
nr_reuse_options = int(worksheet.cell(17, 4).value)
no_data_value_land_price = float(worksheet.cell(18, 4).value)
no_data_value_loc_index = int(worksheet.cell(19, 4).value)
ww_treatment_after_discharge = float(worksheet.cell(20, 4).value)

known_flow_cas_1 = int(worksheet.cell(22, 4).value)
known_flow_cas_2 = int(worksheet.cell(23, 4).value)
known_inv_cost_cas_1 = float(worksheet.cell(24, 4).value)
known_inv_cost_cas_2 = float(worksheet.cell(25, 4).value)
known_oem_cost_cas_1 = float(worksheet.cell(26, 4).value)
known_oem_cost_cas_2 = float(worksheet.cell(27, 4).value)

known_flow_mbr_1 = int(worksheet.cell(29, 4).value)
known_flow_mbr_2 = int(worksheet.cell(30, 4).value)
known_inv_cost_mbr_1 = float(worksheet.cell(31, 4).value)
known_inv_cost_mbr_2 = float(worksheet.cell(32, 4).value)
known_oem_cost_mbr_1 = float(worksheet.cell(33, 4).value)
known_oem_cost_mbr_2 = float(worksheet.cell(34, 4).value)

fee_connection = float(worksheet.cell(36, 4).value)
fee_sanitary = _safe_eval_list(worksheet.cell(37, 4).value, [1.5])
tariff = _safe_eval_list(worksheet.cell(39, 4).value, [5.0])
tariff_reclaimed = _safe_eval_list(worksheet.cell(40, 4).value, [2.5])

Pw = _safe_eval_list(worksheet.cell(42, 4).value, [200, 250, 300, 350, 400, 450, 500, 550])
hRan = _safe_eval_list(worksheet.cell(43, 4).value, [50, 150, 400, 700, 1000, 1500, 2200])

known_reservoir_volume_1 = float(worksheet.cell(45, 4).value)
known_reservoir_volume_2 = float(worksheet.cell(46, 4).value)
known_inv_cost_reservoir_1 = float(worksheet.cell(47, 4).value)
known_inv_cost_reservoir_2 = float(worksheet.cell(48, 4).value)
reservoir_storage_days = 1.25

portion_s1 = _safe_eval_list(worksheet.cell(50, 4).value, [25, 25, 25, 25])
portion_s2 = _safe_eval_list(worksheet.cell(51, 4).value, [25, 25, 25, 25])
portion_s3 = _safe_eval_list(worksheet.cell(52, 4).value, [50, 50, 50, 50])

c_prod_s1 = _safe_eval_list(worksheet.cell(53, 4).value, [1.0, 1.0, 1.0, 1.0])
c_prod_s2 = _safe_eval_list(worksheet.cell(54, 4).value, [1.0, 1.0, 1.0, 1.0])
c_prod_s3 = _safe_eval_list(worksheet.cell(55, 4).value, [1.0, 1.0, 1.0, 1.0])
c_tran_s1 = _safe_eval_list(worksheet.cell(56, 4).value, [0.5, 0.5, 0.5, 0.5])
c_tran_s2 = _safe_eval_list(worksheet.cell(57, 4).value, [0.5, 0.5, 0.5, 0.5])
c_tran_s3 = _safe_eval_list(worksheet.cell(58, 4).value, [0.5, 0.5, 0.5, 0.5])
c_tran_adm = _safe_eval_list(worksheet.cell(59, 4).value, [0.2, 0.2, 0.2, 0.2])
c_dist_staff = _safe_eval_list(worksheet.cell(60, 4).value, [0.5, 0.5, 0.5, 0.5])
c_dist_energy = _safe_eval_list(worksheet.cell(61, 4).value, [0.1, 0.1, 0.1, 0.1])
c_dist_adm = _safe_eval_list(worksheet.cell(62, 4).value, [0.3, 0.3, 0.3, 0.3])
c_source_substitute = _safe_eval_list(worksheet.cell(63, 4).value, [2.0, 2.0, 2.0, 2.0])

max_slope_area = float(worksheet.cell(65, 4).value)
diameter = float(worksheet.cell(66, 4).value)
f = float(worksheet.cell(67, 4).value)
h_suction = float(worksheet.cell(68, 4).value)
h_outlet = float(worksheet.cell(69, 4).value)
local_losses_coef = float(worksheet.cell(70, 4).value)
h_reservoir = float(worksheet.cell(71, 4).value)
density = float(worksheet.cell(72, 4).value)
pump_operation_time = float(worksheet.cell(73, 4).value)
price_average_kwh = float(worksheet.cell(74, 4).value)
fixed_cost = float(worksheet.cell(75, 4).value)
tax_percent = float(worksheet.cell(76, 4).value)

discount_rate = float(worksheet.cell(78, 4).value)
no_of_years = int(worksheet.cell(79, 4).value)
exchange_rate = float(worksheet.cell(84, 4).value)
