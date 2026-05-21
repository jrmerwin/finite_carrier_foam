from pathlib import Path
import math
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
FIG = ROOT / 'figures'
DATA.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

# -------------------------
# Locked data tables from K11/K9I/K11C artifacts
# -------------------------

k9i5_steps = [
    [1,'1085-1882',11,11,10,591037,0,591037,5730007,5730007,True,5730009,0,5730007,True,'(1, 287, 293)','other',True,5730012,1],
    [2,'1085-1882',10,10,9,2360425,0,2360425,5730013,5730013,True,5730015,1,5730013,True,'(1, 243, 288)','other',True,5730018,2],
    [3,'1085-1882',9,9,8,3135796,0,3135796,5730019,5730019,True,5730020,0,5730019,True,'(1, 244, 290)','other',True,5730024,3],
    [4,'1085-1882',8,8,7,3427519,0,3427519,5730025,5730025,True,5730027,1,5730025,True,'(1, 246, 325)','other',True,5730030,4],
    [5,'1085-1882',7,7,6,3685168,0,3685168,5730031,5730031,True,5730033,0,5730031,True,'(1, 155, 294)','other',True,5730036,5],
    [6,'1085-1882',6,6,5,3823027,0,3823027,5730037,5730037,True,5730038,1,5730037,True,'(1, 231, 293)','other',True,5730042,6],
    [7,'1085-1882',5,5,4,3838270,0,3838270,5730043,5730043,True,5730045,0,5730043,True,'(1, 198, 295)','other',True,5730048,7],
    [8,'1085-1882',4,4,3,4437601,0,4437601,5730049,5730049,True,5730051,1,5730049,True,'(1, 248, 326)','other',True,5730054,8],
    [9,'1085-1882',3,3,2,4751257,0,4751257,5730055,5730055,True,5730057,0,5730055,True,'(1, 71, 296)','other',True,5730060,9],
    [10,'1085-1882',2,2,1,5356270,0,5356270,5730061,5730061,True,5730062,1,5730061,True,'(1, 16, 298)','other',True,5730066,10],
    [11,'1085-1882',1,1,0,5687755,0,5687755,5730067,5730067,True,5730069,0,5730067,True,'(1, 141, 299)','other',True,5730072,11],
    [12,'28-2628',4,4,3,2686231,0,2686231,5730073,5730073,True,5730075,0,5730073,True,'(1, 80, 155)','other',True,5730078,12],
    [13,'28-2628',3,3,2,4310062,0,4310062,5730079,5730079,True,5730081,1,5730079,True,'(1, 172, 654)','other',True,5730084,13],
    [14,'28-2628',2,2,1,4817359,0,4817359,5730085,5730085,True,5730086,0,5730085,True,'(1, 156, 656)','other',True,5730090,14],
    [15,'28-2628',1,1,0,5019142,0,5019142,5730091,5730091,True,5730093,1,5730091,True,'(1, 158, 657)','other',True,5730096,15],
]
k9i5_cols = ['global_step','frontier_pair','n_zero_this_frontier_pre_contact','n_zero_this_frontier_post_contact_pre_feeder','n_zero_this_frontier_post_feeder','selected_contact_face_id','selected_contact_rank','contact_lost_ids','contact_gained_ids','replacement_zero_anchor_face_id','contact_conservation_pass','selected_feeder_face_id','selected_feeder_rank','feeder_lost_ids','replacement_spoiled_by_feeder','replacement_state_after_feeder_counts','replacement_state_after_feeder_family','feeder_depletion_pass','bridge_parent_face_id','C_AB_after_step']
df_k9i5 = pd.DataFrame(k9i5_steps, columns=k9i5_cols)
df_k9i5['n_zero_all_frontiers_pre_contact'] = [15,14,13,12,11,10,9,8,7,6,5,4,3,2,1]
df_k9i5['n_zero_all_frontiers_post_contact_pre_feeder'] = [15,14,13,12,11,10,9,8,7,6,5,4,3,2,1]
df_k9i5['n_zero_all_frontiers_post_feeder'] = [14,13,12,11,10,9,8,7,6,5,4,3,2,1,0]
df_k9i5.to_csv(DATA / 'e30_zero_anchor_identity_churn_step_summary.csv', index=False)

k9i4_rows = [
    [1,'1085-1882',0,11,15,591037,0,2,5730009,0,'A',5730012,'162-173','173->162',1.020833,'162,173',10,14,1],
    [2,'1085-1882',1,10,14,2360425,0,2,5730015,1,'B',5730018,'173-866','866->173',1.184426,'173,866',9,13,2],
    [3,'1085-1882',2,9,13,3135796,0,2,5730020,0,'A',5730024,'173-866','173->866',1.187755,'173,866',8,12,3],
    [4,'1085-1882',3,8,12,3427519,0,2,5730027,1,'B',5730030,'91-866','866->91',1.319838,'91,866',7,11,4],
    [5,'1085-1882',4,7,11,3685168,0,2,5730033,0,'A',5730036,'162-1784','1784->162',1.891026,'162,1784',6,10,5],
    [6,'1085-1882',5,6,10,3823027,0,2,5730038,1,'B',5730042,'1153-2119','1153->2119',1.267241,'1153,2119',5,9,6],
    [7,'1085-1882',6,5,9,3838270,0,2,5730045,0,'A',5730048,'162-1350','1350->162',1.487437,'162,1350',4,8,7],
    [8,'1085-1882',7,4,8,4437601,0,2,5730051,1,'B',5730054,'91-866','866->91',1.313253,'91,866',3,7,8],
    [9,'1085-1882',8,3,7,4751257,0,2,5730057,0,'A',5730060,'162-7982','7982->162',4.125,'162,7982',2,6,9],
    [10,'1085-1882',9,2,6,5356270,0,2,5730062,1,'B',5730066,'162-36732','162->36732',17.588235,'162,36732',1,5,10],
    [11,'1085-1882',10,1,5,5687755,0,2,5730069,0,'A',5730072,'162-247','247->162',2.112676,'162,247',0,4,11],
    [12,'28-2628',0,4,4,2686231,0,2,5730075,0,'A',5730078,'1549-2249','2249->1549',1.925926,'1549,2249',3,3,12],
    [13,'28-2628',1,3,3,4310062,0,2,5730081,1,'B',5730084,'78-294','294->78',3.786127,'78,294',2,2,13],
    [14,'28-2628',2,2,2,4817359,0,2,5730086,0,'A',5730090,'78-1549','78->1549',4.184713,'78,1549',1,1,14],
    [15,'28-2628',3,1,1,5019142,0,2,5730093,1,'B',5730096,'78-1549','1549->78',4.138365,'78,1549',0,0,15],
]
k9i4_cols = ['global_step','frontier_pair','local_contact_index','n_zero_this_frontier_pre_contact','n_zero_all_frontiers_pre_contact','locked_contact_face_id','locked_contact_rank','n_linear_feeders','locked_feeder_face_id','locked_feeder_rank','locked_feeder_side','bridge_parent_face_id','bridge_edge_key','bridge_oriented_edge','bridge_chi_km','hub_delta_nodes','n_zero_this_frontier_post_feeder','n_zero_all_frontiers_post_feeder','C_AB_after_step']
df_k9i4 = pd.DataFrame(k9i4_rows, columns=k9i4_cols)
df_k9i4.to_csv(DATA / 'e30_route_funnel_step_summary.csv', index=False)

k9i3_branches = pd.DataFrame([
    [0,'alternate_feeder_5730092',5730092,False,True,5730096,True,'1673050,1910033,1910034','1673050,1910033,1910034','(0, 1, 2)','78-1549','78->1549',658,157,4.170886,2,2,3,3],
    [1,'locked_K9I1_feeder_5730093',5730093,True,True,5730096,True,'1673050,1910033,1910034','1673050,1910033,1910034','(0, 1, 2)','78-1549','1549->78',158,657,4.138365,2,2,3,3],
], columns=['branch_rank','branch_label','branch_feeder_face_id','is_locked_K9I1_feeder','macro_peak_pass','branch_bridge_parent_face_id','bridge_parent_id_matches_K9I1','bridge_face_nodes','bridge_face_node_set','bridge_face_counts','bridge_edge_key','bridge_oriented_edge','bridge_paired_k','bridge_back_m','bridge_chi_km','bridge_u_pre_hub_degree','bridge_v_pre_hub_degree','bridge_u_post_hub_degree','bridge_v_post_hub_degree'])
k9i3_branches.to_csv(DATA / 'e30_final_feeder_confluence_branches.csv', index=False)

c3_chain = pd.DataFrame([
    [5730102,'B','(0, 1, 2)','carrier_C_012','866-786811','786811->866',3,248,62.25,5730018,2,'1085-1882','173-866','866->173',2360425,5730013,5730015,'866',True,False,True],
    [5730108,'B','(0, 1, 2)','carrier_C_012','866-1142509','1142509->866',3,248,62.25,5730030,4,'1085-1882','91-866','866->91',3427519,5730025,5730027,'866',True,False,True],
    [5730120,'B','(0, 1, 2)','carrier_C_012','866-1479203','1479203->866',3,248,62.25,5730054,8,'1085-1882','91-866','866->91',4437601,5730049,5730051,'866',True,False,True],
], columns=['face_id','side_class','current_counts','current_family','child_shell_edge_key','child_oriented_shell_edge','paired_k','back_m','chi_km','origin_parent_bridge_face_id','origin_global_step','origin_frontier_pair','origin_bridge_edge_key','origin_bridge_oriented_edge','origin_source_contact_face_id','origin_replacement_zero_anchor_face_id','origin_source_feeder_face_id','inherited_origin_shell_nodes','inherits_expected_B_hub_node_866','final_bottleneck_scar_pass','route_scar_pass'])
c3_chain.to_csv(DATA / 'e30_bhub_upstream_inheritance_target_chain.csv', index=False)

c4_products = pd.DataFrame([
    [5730090,'','spent',False,'(1, 2, 3)','other',False,'','',np.nan,np.nan,np.nan,5730090,14,'78-1549','78->1549',4817359,5730085,5730086,'',False,False,'spent_final_edge_bridge_parent_identity'],
    [5730096,'','spent',False,'(1, 2, 3)','other',False,'','',np.nan,np.nan,np.nan,5730096,15,'78-1549','1549->78',5019142,5730091,5730093,'',False,False,'spent_final_closure_bridge_parent_identity'],
    [5730138,'','A',True,'(0, 1, 2)','carrier_C_012',True,'78-1605789','1605789->78',3,657,164.5,5730090,14,'78-1549','78->1549',4817359,5730085,5730086,'78',True,False,'pre_final_edge_fracture_scar_product'],
    [5730141,'','B',True,'(0, 1, 2)','carrier_C_012',True,'1549-1673050','1673050->1549',3,158,39.75,5730096,15,'78-1549','1549->78',5019142,5730091,5730093,'1549',False,True,'final_closure_fracture_scar_product'],
], columns=['face_id','role','side_class','active_now','current_counts','current_family','in_capsule_table','shell_edge_key','oriented_shell_edge','paired_k','back_m','chi_km','origin_parent_bridge_face_id','origin_global_step','origin_bridge_edge_key','origin_bridge_oriented_edge','origin_source_contact_face_id','origin_replacement_zero_anchor_face_id','origin_source_feeder_face_id','inherited_final_edge_nodes','inherits_node_78','inherits_node_1549','final_bottleneck_product_class'])
c4_products.to_csv(DATA / 'e30_final_bottleneck_scar_products.csv', index=False)

c5_checkpoints = pd.DataFrame([
    [0,1910046,3,3,'5730102:866-786811;5730108:866-1142509;5730120:866-1479203','866',True,False,1868,24,3,0,False],
    [10,1910056,3,3,'5730102:866-786811;5730108:866-1142509;5730120:866-1479203','866',True,False,1868,24,3,0,False],
    [100,1910146,3,3,'5730102:866-786811;5730108:866-1142509;5730120:866-1479203','866',True,False,1868,24,3,0,False],
    [300,1910346,3,3,'5730102:866-786811;5730108:866-1142509;5730120:866-1479203','866',True,False,1868,24,3,0,False],
    [1000,1911046,3,3,'5730102:866-786811;5730108:866-1142509;5730120:866-1479203','866',True,False,1868,24,3,0,False],
    [3000,1913046,3,3,'5730102:866-786811;5730108:866-1142509;5730120:866-1479203','866',True,False,1868,24,3,0,False],
    [5000,1915046,3,3,'5730102:866-786811;5730108:866-1142509;5730120:866-1479203','866',True,False,1869,24,3,0,False],
], columns=['checkpoint_step','round','B_hub_seed_active_count','B_hub_seed_active_capsule_count','B_hub_seed_shell_edges','B_hub_seed_common_shell_nodes','B_hub_line_graph_proxy_pass','B_hub_strict_shell_k3_pass','n_local_candidate_faces','n_local_capsules','n_local_components','n_local_strict_shell_K3_components','cooling_strict_K3_B_lineage_pass'])
c5_checkpoints.to_csv(DATA / 'e30_bhub_relaxation_checkpoints.csv', index=False)

b8 = pd.DataFrame([
    ['E30_dynamic_10p5','10+5',False,'no_current_zero_anchor_replacement at 318-1929 local_index=9',9,9,0,0,9,0,0,0,False,False],
    ['E30_dynamic_8p7','8+7',False,'no_current_zero_anchor_replacement at 221-592 local_index=7',7,7,0,0,7,0,0,0,False,False],
    ['E30_dynamic_8p4p3','8+4+3',False,'no_current_zero_anchor_replacement at 221-592 local_index=7',7,7,0,0,7,0,0,0,False,False],
], columns=['family_label','decomposition','bridge_peak_pass','stopped_reason','drive_step_count','bridge_peak_C_AB','planned_valid_contacts','dynamic_replacement_contacts','dynamic_no_plan_contacts','final_C_A','final_C_B','final_C_spent','bridge_identity_pass','exact_fracture_law_pass'])
b8.to_csv(DATA / 'e30_dynamic_family_replay_summary.csv', index=False)

strict_guard = pd.DataFrame([{
    'n_strict_K3_candidates':10,
    'n_collision_born_lineage_pass':0,
    'n_exact_frontier_locality_pass':0,
    'n_B_hub_locality_pass':0,
    'claim_class':'ambient_or_unlinked_live_K3_candidate',
}])
strict_guard.to_csv(DATA / 'e30_strict_k3_guardrail_summary.csv', index=False)

# Foam reduced sector summary data
foam_summary = pd.DataFrame([{
    'round': 1_000_000,
    'active_boundary_faces': 2_000_004,
    'active_carriers_C012': 38_185,
    'rho_C': 0.01909246,
    'distinct_count_face_types': 97_223,
    'count_space_entropy': 7.9897,
    'C_C_edge_contacts': 0,
    'C_C_vertex_contacts': 0,
    'paired_collar_success': 1.0,
    'edge_neighborhood_completion': 1.0,
    'max_shared_shell_hub_degree': 86,
}])
foam_summary.to_csv(DATA / 'foam_reduced_sector_summary.csv', index=False)

foam_scale = pd.DataFrame({
    'round':[1e4,1e5,1e6],
    'rho_C':[0.01860,0.01891,0.01909246],
    'dmax':[8,23,56],
})
foam_scale['f_hub'] = 1 - 1/foam_scale['dmax']
foam_scale.to_csv(DATA / 'foam_scale_ladder.csv', index=False)

# Lambda corrections
lP = 1.616255e-35
Lambda0 = 3/(10**122 * lP**2)
Lambda_LCDM = 1.0909e-52 # anchor from foam draft
F_req = Lambda0 / Lambda_LCDM
F_reg = 124/120
rho_C = 0.01909246
F_C = 1 + rho_C
F_combined = F_reg * F_C
lambda_corr = pd.DataFrame([
    ['raw finite-count', 1.0, (Lambda0/Lambda_LCDM - 1)*100],
    ['registry 124/120', F_reg, (Lambda0/(F_reg)/Lambda_LCDM - 1)*100],
    ['carrier 1+rho_C', F_C, (Lambda0/(F_C)/Lambda_LCDM - 1)*100],
    ['combined', F_combined, (Lambda0/(F_combined)/Lambda_LCDM - 1)*100],
    ['required', F_req, 0.0],
], columns=['correction','factor','Lambda_residual_percent'])
lambda_corr.to_csv(DATA / 'lambda_correction_ledger.csv', index=False)

# Main result ledger
ledger = pd.DataFrame([
    ['carrier_vacuum','unique carrier C=(0,1,2)',True,'self-reproducing count-face law'],
    ['carrier_vacuum','hard-core C sea at 1e6, rho_C=0.01909246, no active C-C contacts',True,'reduced-sector run'],
    ['carrier_vacuum','paired capsule collars for extracted carriers',True,'paired-collar success 1.0'],
    ['E30','primary 11+4 route reaches C_AB=15 and fractures 15 -> 8+7+15 spent',True,'K11B5/K11D'],
    ['E30','alternate dynamic E30 families did not reach bridge peak',True,'K11B8 dynamic family replay'],
    ['E30','zero-anchor reroute law: contact conserves, feeder actualizes',True,'K9I5'],
    ['E30','final feeder fork is structurally confluent with capsule orientation duality',True,'K9I3'],
    ['E30','B-hub 866 is upstream route-memory line-graph resonance proxy',True,'K11C3'],
    ['E30','final bottleneck fracture scar localizes to 78-1549',True,'K11C4'],
    ['E30','B-hub does not cool into strict K3 in 5000 undriven steps',True,'K11C5'],
    ['guardrail','strict shell-graph K3/baryon promotion is disallowed',True,'K11C1/K11C2/K11C4'],
], columns=['domain','claim','locked','evidence_source'])
ledger.to_csv(DATA / 'locked_claim_ledger.csv', index=False)

# -------------------------
# Figure generation
# -------------------------

plt.rcParams.update({'font.size': 11})

# Figure 1: carrier density and hub progress
fig, ax1 = plt.subplots(figsize=(7.2,4.2))
ax1.plot(foam_scale['round'], foam_scale['rho_C'], marker='o')
ax1.set_xscale('log')
ax1.set_xlabel('uniform growth round')
ax1.set_ylabel(r'carrier density $\rho_C$')
ax1.set_title('Hard-core carrier sea across scale')
ax1.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / 'fig01_carrier_density.png', dpi=200)
fig.savefig(FIG / 'fig01_carrier_density.pdf')
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2,4.2))
ax.plot(foam_scale['round'], foam_scale['f_hub'], marker='o', label=r'$f_{hub}=1-1/d_{max}$')
ax.axhline(0.9902, linestyle='--', label='closure target')
ax.set_xscale('log')
ax.set_xlabel('uniform growth round')
ax.set_ylabel('hub-condensation proxy')
ax.set_title('Shell-hub condensation trend')
ax.set_ylim(0.85,1.005)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(FIG / 'fig02_hub_progress.png', dpi=200)
fig.savefig(FIG / 'fig02_hub_progress.pdf')
plt.close(fig)

# Figure 2: Lambda correction ledger
fig, ax = plt.subplots(figsize=(8.0,4.2))
labels = lambda_corr['correction']
vals = lambda_corr['Lambda_residual_percent']
ax.bar(range(len(vals)), vals)
ax.axhline(0, linewidth=1)
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(labels, rotation=25, ha='right')
ax.set_ylabel(r'$\Lambda$ residual vs comparison [%]')
ax.set_title('Finite-count Lambda corrections')
fig.tight_layout()
fig.savefig(FIG / 'fig03_lambda_corrections.png', dpi=200)
fig.savefig(FIG / 'fig03_lambda_corrections.pdf')
plt.close(fig)

# Figure 3: E30 zero-anchor funnel
fig, ax = plt.subplots(figsize=(8.0,4.2))
ax.plot(df_k9i5['global_step'], df_k9i5['n_zero_all_frontiers_pre_contact'], marker='o', label='pre-contact zero pool')
ax.plot(df_k9i5['global_step'], df_k9i5['n_zero_all_frontiers_post_contact_pre_feeder'], marker='s', label='post-contact/pre-feeder')
ax.plot(df_k9i5['global_step'], df_k9i5['n_zero_all_frontiers_post_feeder'], marker='^', label='post-feeder')
ax.set_xlabel('bridge-forming step')
ax.set_ylabel('current zero-anchor capacity')
ax.set_title('E30 zero-anchor capacity funnel')
ax.set_xticks(range(1,16))
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(FIG / 'fig04_zero_anchor_funnel.png', dpi=200)
fig.savefig(FIG / 'fig04_zero_anchor_funnel.pdf')
plt.close(fig)

# Figure 4: chi/edge trajectory along E30 bridge formation
fig, ax = plt.subplots(figsize=(8.0,4.2))
ax.plot(df_k9i4['global_step'], df_k9i4['bridge_chi_km'], marker='o')
ax.axvline(11.5, linestyle='--', alpha=0.6)
ax.text(6, max(df_k9i4['bridge_chi_km'])*0.92, '1085-1882 frontier', ha='center')
ax.text(13.5, max(df_k9i4['bridge_chi_km'])*0.92, '28-2628 frontier', ha='center')
ax.set_xlabel('bridge-forming step')
ax.set_ylabel(r'internal capsule $\chi_{km}$')
ax.set_title('E30 bridge-edge chi trajectory')
ax.set_xticks(range(1,16))
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / 'fig05_e30_chi_trajectory.png', dpi=200)
fig.savefig(FIG / 'fig05_e30_chi_trajectory.pdf')
plt.close(fig)

# Figure 5: collision graph schematic
G = nx.Graph()
# groups
A_nodes = ['A1085','A28']
B_nodes = ['B1882','B2628']
zero_nodes = ['Z1','Z2','...','Z15']
carriers = ['C1','C2','C8','C14','C15']
scar_nodes = ['Hub866','Edge78','Edge1549']
G.add_nodes_from(A_nodes+B_nodes+zero_nodes+carriers+scar_nodes)
# frontend links
for z in zero_nodes:
    if z in ['Z1','Z2','...']:
        G.add_edge('A1085',z); G.add_edge(z,'B1882')
    else:
        G.add_edge('A28',z); G.add_edge(z,'B2628')
# bridge carrier links
for c in carriers:
    if c in ['C1','C2','C8']:
        G.add_edge(c,'A1085'); G.add_edge(c,'B1882')
    else:
        G.add_edge(c,'A28'); G.add_edge(c,'B2628')
G.add_edge('C2','Hub866'); G.add_edge('C8','Hub866')
G.add_edge('C14','Edge78'); G.add_edge('C14','Edge1549'); G.add_edge('C15','Edge78'); G.add_edge('C15','Edge1549')
# positions
pos = {
    'A1085':(-3,1.2), 'A28':(-3,-1.2),
    'B1882':(3,1.2), 'B2628':(3,-1.2),
    'Z1':(-1.2,1.8),'Z2':(-0.2,1.8),'...':(0.8,1.8),'Z15':(0,-1.8),
    'C1':(-1.5,0.6),'C2':(-0.6,0.6),'C8':(0.6,0.6),'C14':(-0.4,-0.6),'C15':(0.6,-0.6),
    'Hub866':(0,0.0),'Edge78':(1.4,-0.2),'Edge1549':(1.4,-1.0),
}
node_colors=[]
for n in G.nodes():
    if n.startswith('A'):
        node_colors.append('#8ecae6')
    elif n.startswith('B'):
        node_colors.append('#ffb703')
    elif n.startswith('Z') or n=='...':
        node_colors.append('#dddddd')
    elif n.startswith('C'):
        node_colors.append('#90be6d')
    elif n=='Hub866':
        node_colors.append('#c77dff')
    else:
        node_colors.append('#f94144')
fig, ax = plt.subplots(figsize=(9.0,5.0))
nx.draw_networkx_edges(G,pos,ax=ax,alpha=0.45,width=1.5)
nx.draw_networkx_nodes(G,pos,ax=ax,node_color=node_colors,node_size=1100,edgecolors='black',linewidths=0.8)
labels = {
    'A1085':'A\n1085','A28':'A\n28','B1882':'B\n1882','B2628':'B\n2628',
    'Z1':'Z','Z2':'Z','...':'...','Z15':'final Z\n5019142',
    'C1':'C_AB\n1','C2':'C_AB\n2','C8':'C_AB\n8','C14':'C_AB\n14','C15':'C_AB\n15',
    'Hub866':'upstream\nhub 866','Edge78':'scar\n78','Edge1549':'scar\n1549'
}
nx.draw_networkx_labels(G,pos,labels=labels,ax=ax,font_size=9)
ax.annotate('zero-anchor funnel drains 15 → 0', xy=(0,2.05), ha='center', fontsize=12)
ax.annotate('route-memory scar', xy=(0,0.25), xytext=(-1.8,-0.3), arrowprops=dict(arrowstyle='->'), fontsize=10)
ax.annotate('final edge-fracture scar', xy=(1.1,-0.65), xytext=(2.2,-1.6), arrowprops=dict(arrowstyle='->'), fontsize=10)
ax.set_title('Graph view of the E30 collision channel')
ax.axis('off')
fig.tight_layout()
fig.savefig(FIG / 'fig06_collision_graph_schematic.png', dpi=220)
fig.savefig(FIG / 'fig06_collision_graph_schematic.pdf')
plt.close(fig)

# Figure 6: scar taxonomy
fig, ax = plt.subplots(figsize=(9,4.4))
ax.axis('off')
boxes = [
    (0.12,0.52,'Global capacity law\nzero-anchor funnel\ncontact conserves, feeder actualizes'),
    (0.50,0.72,'Upstream route-memory scar\nB-hub node 866\nfaces 5730102/108/120'),
    (0.50,0.28,'Final edge-fracture scar\n78–1549\nproducts 5730138/5730141'),
]
for x,y,text in boxes:
    ax.text(x,y,text,ha='center',va='center',bbox=dict(boxstyle='round,pad=0.5',fc='white',ec='black'),fontsize=11)
ax.annotate('',xy=(0.38,0.67),xytext=(0.24,0.58),arrowprops=dict(arrowstyle='->',lw=1.5))
ax.annotate('',xy=(0.38,0.36),xytext=(0.24,0.49),arrowprops=dict(arrowstyle='->',lw=1.5))
ax.text(0.82,0.52,'Strict shell-graph K3\npromotion disallowed\n(10 ambient/unlinked candidates)',ha='center',va='center',bbox=dict(boxstyle='round,pad=0.5',fc='#f7f7f7',ec='black'),fontsize=10)
ax.annotate('',xy=(0.73,0.52),xytext=(0.61,0.52),arrowprops=dict(arrowstyle='-[,widthB=3.5,lengthB=0.4',lw=1.5))
fig.tight_layout()
fig.savefig(FIG / 'fig07_scar_taxonomy.png', dpi=220)
fig.savefig(FIG / 'fig07_scar_taxonomy.pdf')
plt.close(fig)

# Figure 7: B hub relaxation
fig, ax = plt.subplots(figsize=(8,4.2))
ax.plot(c5_checkpoints['checkpoint_step'], c5_checkpoints['B_hub_seed_active_capsule_count'], marker='o', label='active B-hub capsules')
ax.plot(c5_checkpoints['checkpoint_step'], c5_checkpoints['n_local_strict_shell_K3_components'], marker='s', label='local strict shell-K3 hits')
ax.set_xlabel('undriven relaxation step')
ax.set_ylabel('count')
ax.set_title('B-hub relaxation: no immediate strict-K3 cooling')
ax.set_ylim(-0.2,3.4)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(FIG / 'fig08_bhub_relaxation.png', dpi=200)
fig.savefig(FIG / 'fig08_bhub_relaxation.pdf')
plt.close(fig)

# Figure 8: final feeder confluence
fig, ax = plt.subplots(figsize=(7.5,4.2))
ax.axis('off')
ax.text(0.5,0.88,'Final contact 5019142',ha='center',va='center',bbox=dict(boxstyle='round',fc='white',ec='black'),fontsize=11)
ax.text(0.25,0.55,'feeder 5730092\nA orientation\n78→1549\nχ=4.1709',ha='center',va='center',bbox=dict(boxstyle='round',fc='white',ec='black'),fontsize=10)
ax.text(0.75,0.55,'feeder 5730093\nB orientation\n1549→78\nχ=4.1384',ha='center',va='center',bbox=dict(boxstyle='round',fc='white',ec='black'),fontsize=10)
ax.text(0.5,0.22,'same bridge parent 5730096\nsame face-node set\nsame undirected edge 78–1549',ha='center',va='center',bbox=dict(boxstyle='round',fc='white',ec='black'),fontsize=10)
ax.annotate('',xy=(0.32,0.61),xytext=(0.47,0.82),arrowprops=dict(arrowstyle='->',lw=1.3))
ax.annotate('',xy=(0.68,0.61),xytext=(0.53,0.82),arrowprops=dict(arrowstyle='->',lw=1.3))
ax.annotate('',xy=(0.43,0.32),xytext=(0.29,0.48),arrowprops=dict(arrowstyle='->',lw=1.3))
ax.annotate('',xy=(0.57,0.32),xytext=(0.71,0.48),arrowprops=dict(arrowstyle='->',lw=1.3))
ax.set_title('Final feeder confluence with capsule-orientation duality')
fig.tight_layout()
fig.savefig(FIG / 'fig09_final_feeder_confluence.png', dpi=220)
fig.savefig(FIG / 'fig09_final_feeder_confluence.pdf')
plt.close(fig)

print('Created data and figures under', ROOT)
