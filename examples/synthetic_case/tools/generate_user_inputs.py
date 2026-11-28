#!/usr/bin/env python3
"""Create a synthetically parameterized, indexed Sheet1 workbook for Operwas.

Creates the indexed XLSX workbook consumed by the Operwas openpyxl loader.
Values are illustrative, *not* locally calibrated engineering costs.
"""
from pathlib import Path
import argparse
import json
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

# Original user_inputs.py consumes exact 0-based row indices, column 4 ('E').
# These parameters are a complete synthetic economics example, not calibration.
A={
  2:('num_locations',4,'zones'),3:('total_population',15000,'inhabitants'),
  4:('water_consumption',str([0.1]*4),'m3/day/person'),
  5:('losses_infiltration',0.1,'fraction'),6:('coef_peak',2.4,'ratio'),
  7:('inhabit_per_household',4,'persons/household'),
  8:('losses_distribution',str([0.15]*4),'fraction'),
  9:('losses_transmission',str([0.1]*4),'fraction'),
  10:('collection_efficiency',str([0.85]*4),'fraction'),
  11:('urb_irrig_use_coef',0.07,'fraction'),
  13:('area_usage_cas',1.1,'m2 per (m3/day)'),14:('area_usage_mbr',0.6,'m2 per (m3/day)'),
  15:('irr_oper_agr',0.004,'m3/day/m2'),16:('irr_oper_urb',0.003,'m3/day/m2'),
  17:('nr_reuse_options',3,'classes'),18:('no_data_value_land_price',42,'synthetic currency/m2'),
  19:('no_data_value_loc_index',3,'zone index'),20:('ww_treatment_after_discharge',0.5,'synthetic currency/m3'),
  22:('known_flow_cas_1',150,'m3/day'),23:('known_flow_cas_2',2000,'m3/day'),
  24:('known_inv_cost_cas_1',300000,'currency'),25:('known_inv_cost_cas_2',2500000,'currency'),
  26:('known_oem_cost_cas_1',18000,'currency/year'),27:('known_oem_cost_cas_2',160000,'currency/year'),
  29:('known_flow_mbr_1',150,'m3/day'),30:('known_flow_mbr_2',2000,'m3/day'),
  31:('known_inv_cost_mbr_1',500000,'currency'),32:('known_inv_cost_mbr_2',3500000,'currency'),
  33:('known_oem_cost_mbr_1',26000,'currency/year'),34:('known_oem_cost_mbr_2',240000,'currency/year'),
  36:('fee_connection',300,'currency/household'),37:('fee_sanitary',str([0.75]*4),'currency/m3'),
  39:('tariff',str([2.0]*4),'currency/m3'),40:('tariff_reclaimed',str([0.95]*4),'currency/m3'),
  42:('Pw',str([80,100,125,160,200,250,300,360]),'currency/m'),
  43:('hRan',str([50,150,400,700,1000,1500,2200]),'m'),
  45:('known_reservoir_volume_1',100,'m3'),46:('known_reservoir_volume_2',1000,'m3'),
  47:('known_inv_cost_reservoir_1',50000,'currency'),48:('known_inv_cost_reservoir_2',360000,'currency'),
  50:('portion_s1',str([50]*4),'percent'),51:('portion_s2',str([30]*4),'percent'),
  52:('portion_s3',str([20]*4),'percent'),
  53:('c_prod_s1',str([0.5]*4),'currency/m3'),54:('c_prod_s2',str([1.0]*4),'currency/m3'),
  55:('c_prod_s3',str([1.5]*4),'currency/m3'),56:('c_tran_s1',str([0.15]*4),'currency/m3'),
  57:('c_tran_s2',str([0.25]*4),'currency/m3'),58:('c_tran_s3',str([0.35]*4),'currency/m3'),
  59:('c_tran_adm',str([0.10]*4),'currency/m3'),60:('c_dist_staff',str([0.10]*4),'currency/m3'),
  61:('c_dist_energy',str([0.12]*4),'currency/m3'),62:('c_dist_adm',str([0.10]*4),'currency/m3'),
  63:('c_source_substitute',str([1.0]*4),'currency/m3'),
  65:('max_slope_area',0.2,'unitless'),66:('diameter',0.15,'m'),67:('f',0.03,'Darcy friction factor'),
  68:('h_suction',2.0,'m'),69:('h_outlet',2.0,'m'),70:('local_losses_coef',1.0,'dimensionless'),
  71:('h_reservoir',4.0,'m'),72:('density',1000,'kg/m3'),73:('pump_operation_time',20,'h/day'),
  74:('price_average_kwh',0.15,'currency/kWh'),75:('fixed_cost',10000,'currency'),
  76:('tax_percent',0.05,'fraction'),78:('discount_rate',0.05,'fraction'),
  79:('no_of_years',20,'years'),84:('exchange_rate',1.0,'synthetic/local')}


def make(path:Path):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    wb=Workbook();sh=wb.active;sh.title='Sheet1'
    for r in range(85):
        if r==0: row=['OPERWAS SYNTHETIC BENCHMARK','','','','']
        elif r==1: row=['Not real prices; indexed according to src/user_inputs.py','','','','']
        else:
            label,v,unit=A.get(r,('','',''))
            row=[str(r),label,unit,'',v]
        sh.append(row)
    for col,w in [('A',13),('B',34),('C',26),('D',4),('E',37)]:sh.column_dimensions[col].width=w
    for cell in sh[1]:cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='0E5960')
    sh.freeze_panes='A3';wb.save(path)
    (path.parent/'synthetic_input_assumptions.json').write_text(json.dumps({v[0]:{'value':v[1],'units':v[2],'excel_row_0based':k} for k,v in A.items()},indent=2))
    print('Created',path,'indexed input variables',len(A))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();make(a.output)
