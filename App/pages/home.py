# Copyright (c) [2026] [Eleonora Panini - UniMoRe]. All rights reserved.
# This code is for portfolio purposes only and may not be copied, 
# distributed, or reused without written permission.
import os
import io
import json
import nicegui
from nicegui import ui, app, run , client
import asyncio
import datetime
from groq import Groq
import urllib.parse
#from nicegui_toolkit import inject_layout_tool


from core import *
from layout import *

#MODULES_LOCKED = os.getenv("MODULES_LOCKED", "True") == "True"
#inject_layout_tool()
#<link href="https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&display=swap" rel="stylesheet">
ui.add_head_html("""
    
                 <style> 
                 @font-face {
        font-family: 'Roboto';
        font-style: normal;
        font-weight: 300;
        src: url('/static/roboto-v50-latin-300.woff2') format('woff2');
    }
    @font-face {
        font-family: 'Roboto';
        font-style: normal;
        font-weight: 400;
        src: url('/static/roboto-v50-latin-regular.woff2') format('woff2');
    }
    @font-face {
        font-family: 'Roboto';
        font-style: normal;
        font-weight: 500;
        src: url('/static/roboto-v50-latin-500.woff2') format('woff2');
    }
    @font-face {
        font-family: 'Roboto';
        font-style: normal;
        font-weight: 700;
        src: url('/static/roboto-v50-latin-700.woff2') format('woff2');
    }
                 .description-on-dark {
    color: #ffffff !important;
    text-shadow: 0 1px 2px rgba(0,0,0,0.3); /* Ombra leggermente più leggera rispetto al titolo */
    

}
</style>""")
def create_routes():
    
    @ui.page('/main')
    def main_menu():
   
        #ui.run_javascript('window.__nicegui__.requestTimeout = 5000')
        main_layout(" COSMO-EDU-LAB")
        
                
        
        with ui.column().classes('w-full items-center p-8'):
            with ui.column().classes('w-fit max-w-[96vw] mx-auto px-8 py-4 bg-slate-900/75 backdrop-blur-sm border border-slate-500/40 rounded-2xl shadow-lg items-center'):
                ui.label(f"Welcome, {app.storage.user.get('name', 'Explorer')}!").classes('text-5xl font-extrabold text-white drop-shadow-[0_2px_2px_rgba(0,0,0,0.8)] tracking-wide').props('role=note tabindex=0')
                ui.label('"The cosmos is within us. We are made of star-stuff." — Carl Sagan').classes('italic text-xl md:text-2xl lg:text-3xl text-blue-100 mt-3 font-serif drop-shadow-md text-center lg:whitespace-nowrap').props('tabindex=0')
            ui.html('''
                <style>
                    .modulo-container { 
                        position: relative; 
                        display: flex; 
                        flex-direction: column; 
                        align-items: center; 
                        z-index: 10; 
                    }
                    .modulo-container:hover, .modulo-container:focus-within { 
                        z-index: 50; 
                    }
                    .menu-tendina {
                        opacity: 0;
                        visibility: hidden;
                        transform: translateY(-15px) scale(0.95);
                        pointer-events: none;
                        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
                        position: absolute;
                        top: 98%; /* Appare appena sotto il cerchio */
                        width: 18rem; 
                    }
                    .modulo-container:hover .menu-tendina,
                    .modulo-container:focus-within .menu-tendina {
                        opacity: 1;
                        visibility: visible;
                        transform: translateY(0) scale(1);
                        pointer-events: auto;
                    }
                </style>
            ''')

          
            module_panels = {
                1: [
                    ('intro', 'Structures of the Universe', '🌌'),
                    ('discovery', 'Discoveries Timeline', '🔭'),
                    ('universe', 'Universe Evolution', '⏳'),
                    ('instrument', 'Observational Methods', '📡'),
                    ('galaxy', 'Galaxies', '🌀'),
                    ('milky_way', 'Milky Way', '🌌'),
                    ('stars', 'Stars', '✨'),
                    ('particles', 'Particles', '⚛️')
                ],
                2: [
                    ('kepler', 'Kepler laws planets', '🌍'),
                    ('gal', 'Galaxy rotation curve', '📈'),
                    ('galdm', 'Galaxy mass & DM', '⚖️'),
                    ('cluster', 'Cluster velocity', '🚀'),
                    ('clusdm', 'Cluster mass & DM', '🌌')
                ],
                3: [
                    ('planck', 'Planck spectrum', '🌡️'),
                    ('index', 'CMB Adiabatic Index', '📉'),
                    ('radmat', 'Radiation & Matter', '⚖️')
                ],
                4: [
                    ('redshift', 'Cosmological Redshift', '🌈'),
                    ('hubble', 'Hubble law', '🔭'),
                    ('cmb', 'CMB & Dark Energy', '🌌')
                ]
            }

            def handle_card_click(mod):
                """Quando si clicca sulla CARD principale, forza il ritorno al primo panel di default"""
                defaults = {
                    1: ('module1_selected', 'intro'),
                    2: ('module2_selected', 'kepler'),
                    3: ('module3_selected_tab', 'planck'),
                    4: ('module4_selected', 'redshift'),
                }
                key, default_val = defaults[mod]
                app.storage.user[key] = default_val
                ui.navigate.to(f'/module{mod}?tab={default_val}')

            def handle_dropdown_click(mod, key, val):
                """Quando si sceglie una voce dal Quick Access, passa il pannello nell'URL (funziona anche in iframe HF)"""
                app.storage.user[key] = val
                ui.navigate.to(f'/module{mod}?tab={val}')
            with ui.grid(columns=4).classes('w-full justify-center gap-10 mt-8 mb-8 flex-wrap relative z-30'):
                module_titles = [
                    "Introduction to Cosmology","Dark Matter","Universe History & CMB" ,"Redshift & Universe Expansion"
                ]
                
                star_style = (
                        'w-72 h-72 rounded-full flex flex-col items-center justify-center text-center p-4 '
                        'cursor-pointer transition-all duration-500 ease-in-out '
                        'bg-gradient-to-br from-yellow-100 via-yellow-200 to-yellow-500 ' 
                        'border-4 border-white/50 ' 
                        'shadow-[0_0_40px_rgba(255,223,0,0.6)] ' 
                        'hover:scale-110 hover:shadow-[0_0_60px_rgba(255,255,255,0.9)]' 
                )
                
                for i, title in enumerate(module_titles, 1):
                    is_locked = (i in [3, 4]) and are_advanced_modules_locked()
                    
                    current_style = star_style
                    if is_locked:
                        current_style = current_style.replace('cursor-pointer', 'cursor-not-allowed') + ' opacity-75 grayscale'
                    
                    with ui.element('div').classes('modulo-container'):

                        card = ui.card().classes(current_style).props(
                            f'role=button tabindex=0 aria-label="{"Locked" if is_locked else "Go to"} module {i}: {title}"'
                        )
                        
                        if is_locked:
                            def show_coming_soon(e):
                                accessible_notify('Module under development: coming soon', type_='warning')
                            card.on('click', show_coming_soon)
                            card.on('keydown.enter', show_coming_soon)
                        else:
                          
                            card.on('click', lambda e, idx=i: handle_card_click(idx))
                            card.on('keydown.enter', lambda e, idx=i: handle_card_click(idx))
                        
                        with card: 
                            if is_locked:
                                ui.label('🔒').classes('text-6xl absolute top-4 opacity-50')
                            else:
                                ui.label(f'{i}').classes('text-6xl font-black text-yellow-600/30 absolute top-4')
                            
                            ui.label(title).classes('text-2xl font-semibold text-slate-800 leading-tight')

                        if i in module_panels and not is_locked:
                            with ui.column().classes(
                                "menu-tendina flex-col gap-2 p-4 "
                                "bg-slate-900/95 backdrop-blur-xl rounded-2xl border border-blue-400/40 "
                                "shadow-[0_20px_50px_rgba(0,0,0,0.8)]"
                            ):
                               
                                ui.element('div').classes("absolute -top-2 left-1/2 -translate-x-1/2 w-4 h-4 bg-slate-900 rotate-45 border-t border-l border-blue-400/40")
                                
                                ui.label('Quick Access').classes('text-blue-300 text-xs font-bold uppercase tracking-widest text-center w-full mb-1 border-b border-blue-500/30 pb-2')
                                
                                if i == 1:
                                    tab_storage_key = 'module1_selected'
                                elif i == 2:
                                    tab_storage_key = 'module2_selected'
                                elif i == 3:
                                    tab_storage_key = 'module3_selected_tab'
                                elif i == 4:
                                    tab_storage_key = 'module4_selected'
                                
                              
                                for tab_val, tab_label, icon in module_panels[i]:
                                    
                                    ui.button(
                                        f"{icon} {tab_label}", 
                                      
                                        on_click=lambda e, m=i, k=tab_storage_key, v=tab_val: handle_dropdown_click(m, k, v)
                                    ).classes(
                                        'w-full !bg-blue-800/30 hover:!bg-blue-600/60 text-blue-100 '
                                        'font-semibold border border-blue-500/20 rounded-lg '
                                        'transition-all duration-200 text-sm px-4 py-2 flex justify-start text-left'
                                    ).props(f'flat no-caps aria-label="Quick access to {tab_label}"')
            
        with ui.row().classes('w-fit max-w-[96vw] mx-auto px-8 py-4 mt-2 mb-6 bg-slate-900/75 backdrop-blur-sm border border-slate-500/40 rounded-2xl shadow-lg justify-center relative z-10'):
            ui.label(
                "Cosmo-Edu Lab is your interactive platform to explore the Universe.\n"
                "Through an immersive journey, bridge the gap\n"
                "between classical physics and modern cosmology."
            ).classes('font-bold text-xl md:text-2xl text-blue-100 drop-shadow-md text-center lg:whitespace-pre whitespace-pre-wrap leading-relaxed').props('role=heading aria-level=2 tabindex=0')
    
        if (app.storage.user.get('name') or '').lower() == 'admin':
            async def download_all_logs_csv():
                accessible_notify('Syncing logs from all PCs & Cloud...', type_='info')
                csv_path, count = await run.io_bound(build_merged_research_csv)
                accessible_notify(f'Ready! Exporting {count} events from all PCs.', type_='success')
                ui.download(csv_path, filename='cosmo_all_research_logs.csv')

            with ui.row().classes('w-fit mx-auto gap-4 mt-2 mb-6 p-3 bg-slate-900/90 border border-emerald-400/50 rounded-xl shadow-lg items-center'):
                ui.label('🔐 Admin Tools:').classes('text-emerald-300 font-bold text-base')
                aria_button(
                    '📊 Download All Logs (CSV)',
                    'Download merged research logs from all computers as CSV',
                    on_click=download_all_logs_csv
                ).classes('!bg-green-600 hover:!bg-green-700 text-white font-bold px-4 py-2 rounded-lg')
                aria_button(
                    '⚙️ Admin Export Page',
                    'Open full admin export page',
                    on_click=lambda: ui.navigate.to('/admin-export')
                ).classes('!bg-blue-600 hover:!bg-blue-700 text-white font-bold px-4 py-2 rounded-lg')
                m34_unlocked = not are_advanced_modules_locked()
                def toggle_admin_m34():
                    app.storage.user['admin_unlock_m34'] = not app.storage.user.get('admin_unlock_m34', False)
                    ui.navigate.to('/main')
                aria_button(
                    '🔓 Modules 3–4: ON' if m34_unlocked else '🔒 Modules 3–4: OFF',
                    'Toggle visibility of Modules 3 and 4 for admin session',
                    on_click=toggle_admin_m34
                ).classes(
                    ('!bg-purple-600 hover:!bg-purple-700' if m34_unlocked else '!bg-slate-700 hover:!bg-slate-600')
                    + ' text-white font-bold px-4 py-2 rounded-lg'
                )
    @ui.page('/physics-links')
    def physics_links():
      
        main_layout("Classical Physics → Cosmology Connections")
        def make_wiki_links(text_list_str):
            if not text_list_str: return ""
            items = text_list_str.split(',')
            links = []
            for item in items:
                item = item.strip()
                if not item: continue
            
             
                safe_slug = urllib.parse.quote(item.replace(' ', '_'))
              
                full_url = f"https://en.wikipedia.org/wiki/{safe_slug}"
            
             
                link_html = (
                    f'<a href="{full_url}" target="_blank" '
                    f'class="text-cyan-300 hover:text-cyan-100 underline decoration-cyan-500 '
                    f'hover:decoration-cyan-100 transition-all font-medium" '
                    f'onclick="event.stopPropagation();">{item}</a>'
                )
                links.append(link_html)
            return ", ".join(links)
       
        table_data = [
          ("Introduction to Cosmology", 
           "Observable universe,Cosmic distance ladder,Unit of measurement,Astronomy,Microcosm–macrocosm analogy",
           "Universe,Galaxy,Star,Hertzsprung–Russell diagram,Elementary particle,Standard Model", 
           "/module1"),
           ("Dark Matter", 
           "Circular motion,Gravity,Conservation of energy,Centripetal force,Newton's law of universal gravitation,Kepler's laws of planetary motion,Kinetic energy,Gravitational potential energy", 
           "Galaxy rotation curve,Missing mass problem,Virial theorem,Dark matter,Abundance of the chemical elements", 
           "/module2"),
        
           
          ("Universe History & CMB", 
           "Thermodynamics,Thermal radiation,Black-body radiation,Adiabatic process,Heat capacity ratio,Stefan–Boltzmann law", 
           "Chronology of the universe,Cosmic microwave background,Planck's law,Galaxy formation and evolution,Matter,Energy density,Mass–energy equivalence,Photon", 
           "/module3"),
             ("Redshift & Universe Expansion", 
           "Doppler effect,Optics,Velocity,Wave,Frequency,Radiant flux,Wavelength,Relativistic speed",
           "Redshift,Cosmic distance ladder,Type Ia supernova,Luminosity,Hubble's law,Accelerating expansion of the universe,Expansion of the universe,Dark energy,Lambda-CDM model", 
           "/module4")
          
        ]
        
       
        rows = [
            {
                'classical': title, 
                'topics': make_wiki_links(classical), 
                'cosmo': make_wiki_links(cosmo),    
                'link': link
            } 
            for title, classical, cosmo, link in table_data
        ]
            
        with ui.card().classes('w-full !bg-slate rounded-3xl shadow-2xl p-0 overflow-hidden border-4 border-blue-500/30 mx-auto'):
            table = ui.table(
                columns=[
                    {'name': 'classical', 'label': 'Module', 'field': 'classical', 'align': 'left', 'classes': 'w-1/4 font-bold text-white-700'},
                    {'name': 'topics', 'label': 'Core Physics', 'field': 'topics', 'align': 'left', 'classes': 'w-1/3'},
                    {'name': 'cosmo', 'label': 'Cosmology', 'field': 'cosmo', 'align': 'left', 'classes': 'w-1/3'},
                ],
                rows=rows,
                row_key='classical'
            ).classes('w-full') \
                .props('flat separator="cell" hide-bottom role=table tabindex=0 aria-label="Connections between Classical Physics and Cosmology"') 

         
            table.add_slot('header', r'''
                    <q-tr :props="props" class="bg-gradient-to-r from-blue-700 to-cyan-600 text-white">
                        <q-th v-for="col in props.cols" :key="col.name" :props="props" 
                              style="font-size: 24px !important; line-height: 1.2 !important; font-weight: 800; white-space: normal !important;"
                              class="uppercase tracking-wider p-6 text-left">
                            {{ col.label }}
                        </q-th>
                    </q-tr>
                ''')

          
            table.add_slot('body', r'''
                    <q-tr :props="props">
                        <q-td key="classical" :props="props" 
                              style="font-size: 20px !important; line-height: 1.5 !important; white-space: normal !important; min-width: 200px; vertical-align: top;"
                              class="!text-white-900 p-6 font-bold">
                            {{ props.row.classical }}
                        </q-td>
                        
                        <q-td key="topics" :props="props" 
                              style="font-size: 20px !important; line-height: 1.5 !important; white-space: normal !important; min-width: 200px; vertical-align: top;"
                              class="!text-white-900 p-6">
                            <div v-html="props.row.topics"></div>
                        </q-td>
                        
                        <q-td key="cosmo" :props="props" 
                              style="font-size: 20px !important; line-height: 1.5 !important; white-space: normal !important; min-width: 200px; vertical-align: top;"
                              class="!text-white-900 p-6">
                            <div v-html="props.row.cosmo"></div>
                        </q-td>
                    </q-tr>
                ''')

      
        with ui.row().classes('mt-12 gap-8 justify-center w-full flex-wrap'):
            for title, classical, cosmo, link in table_data:
                module_num = title.split('.')[0] if '.' in title else "Link"
                display_num = str(table_data.index((title, classical, cosmo, link)) + 1)
                
               
                is_locked = (link in ['/module3', '/module4']) and are_advanced_modules_locked()
                btn_text = f"🔒 Module {display_num}" if is_locked else f"Go to Module {display_num}"
                
              
                btn = aria_button(btn_text, f"Go to {title}", 
                    on_click=safe_click(lambda l=link, locked=is_locked: accessible_notify('Module under development: coming soon', type_='warning') if locked else ui.navigate.to(l))
                ).classes('!bg-cyan-600 hover:!bg-cyan-500 text-white text-xl font-bold py-4 px-10 rounded-full shadow-[0_4px_0_rgb(21,94,117)] transition-transform active:translate-y-1 active:shadow-none border-2 border-white/20')
                
                
                if is_locked:
                    btn.classes('opacity-60 grayscale cursor-not-allowed')
    @ui.page('/physics-program')
    def physics_program():
    
        main_layout("Physics Curriculum → Cosmology Modules")
        with ui.column().classes('w-full items-center p-6'):
            
            ui.label("Physics Curriculum Integration").classes('text-5xl font-black text-white drop-shadow-lg mb-10 text-center').props('role=heading aria-level=1 tabindex=0')

            physics_curriculum = [
            ("1st–2nd Year", [
                ("Scalar and vectorial measures and units", "/module1"),
                ("Geometry optics: reflection and refraction", "/module4"),
                ("Thermal phenomena: temperature, heat, thermal balance", "/module3"),
                ("Mechanics: motion, forces, Newton’s laws", "/module2"),
            ]),
            ("3rd–4th Year", [
                ("Relativity: reference systems, principles", "/module4"),
                ("Conservation laws: energy, fluids", "/module2"),
                ("Gravitation: Kepler, Newton, cosmological systems", "/module2"),
                ("Thermodynamics: gas laws, kinetic theory", "/module3"),
                ("Waves: mechanical, interference, diffraction", "/module4"),
                ("Electromagnetism: fields, energy, potential", "/module4"),
            ]),
            ("5th Year", [
                ("Electromagnetism: induction, Maxwell, EM waves", "/module4"),
                ("Micro & macro cosmos: space-time, energy", "/module1"),
                ("Relativity: Einstein’s principles, dilation, contraction", "/module4"),
                ("Quantum light: Planck, photoelectric, De Broglie", "/module3"),
            ]),
        ]

        

                       
            with ui.column().classes('w-full max-w-5xl gap-8'):
                for year, topics in physics_curriculum:
                    
                    
                    with ui.expansion(year, icon='school').classes(
                        'w-full bg-gradient-to-r from-blue-50 to-white rounded-2xl overflow-hidden shadow-xl border border-blue-200 transition-all duration-300'
                    ).props(
                        f'header-class="text-3xl font-bold text-blue-900 bg-blue-100/80 p-6" '
                        f'expand-icon-class="text-blue-900 text-4xl" '
                        f'role=region aria-label="{year}"'
                    ):
                        ui.run_javascript(f"""
                const exp = document.querySelector('[aria-label="{year} physics topics"]');
                if (exp) exp.addEventListener('click', () => {{
                    exp.setAttribute('aria-expanded', exp.open);
                }});
            """)
                        with ui.column().classes('p-6 w-full !bg-white'):
                            for topic, link in topics:
                                if link:
                                   
                                    is_locked = (link in ['/module3', '/module4']) and are_advanced_modules_locked()
                                    btn_text = f"🔒 {topic}" if is_locked else topic

                                   
                                    btn = aria_button(
                                        btn_text,
                                        f"Go to {topic}",
                                        on_click=safe_click(lambda l=link, locked=is_locked: accessible_notify('Module under development: coming soon', type_='warning') if locked else ui.navigate.to(l))
                                    ).classes(
                                        'w-full text-left text-xl font-semibold !text-slate-800 '
                                        'hover:!text-blue-600 hover:bg-blue-50 py-4 px-6 rounded-xl '
                                        'transition-colors border-b border-gray-100 last:border-0 '
                                        '!shadow-none !bg-transparent' 
                                    )
                                    
                                   
                                    if is_locked:
                                        btn.classes('opacity-60 cursor-not-allowed hover:!text-slate-800 hover:bg-transparent')
                                else:
                                    ui.label(topic).classes('text-gray-500 ml-6 py-3 italic text-xl')



    @ui.page('/reflections')
    def all_reflections():
     
        main_layout("Student Reflections")

        with ui.column().classes('w-full items-center p-6'):
            
          
            with ui.column().classes('w-full max-w-4xl !bg-white/95 !text-black p-8 rounded-2xl shadow-2xl border border-gray-200'):
                
                user = app.storage.user.get('name')
                
                if (user or '').lower() == 'admin':
                    ui.label('📒 All Reflections (Admin View)').classes('text-3xl font-extrabold text-indigo-900 mb-6 border-b-2 border-indigo-200 pb-2 w-full').props('role=heading aria-level=2 tabindex=0')
                    
                    entries = app_data.get('reflection_log', [])
                    
                    if not entries:
                        ui.label("No reflections recorded yet.").classes('text-lg text-gray-500 italic')
                    else:
                        for entry in entries:
                            ui.markdown(entry).classes('p-4 mb-4 bg-gray-50 rounded-lg border-l-4 border-indigo-500 text-lg text-slate-800 shadow-sm')
                    def download_ai_logs():
                        logs = app_data.get('ai_chat_log', [])
                        payload = json.dumps(logs, ensure_ascii=False, indent=2).encode('utf-8')
                        ui.download(payload, filename='cosmo_ai_tutor_logs.json')

                    with ui.row().classes('w-full justify-between items-center mt-8 mb-4 border-t-2 border-indigo-200 pt-6'):
                        ui.label(f"🤖 AI Tutor Research Logs ({len(app_data.get('ai_chat_log', []))} turns)").classes('text-2xl font-extrabold text-indigo-900')
                        aria_button('Download AI Logs (JSON)', 'Download AI tutor logs', on_click=download_ai_logs).classes('!bg-green-600 hover:!bg-green-700 text-white font-bold px-4 py-2 rounded-lg')
                else:
                    ui.label('🗒️ Your Reflections').classes('text-3xl font-extrabold text-indigo-900 mb-6 border-b-2 border-indigo-200 pb-2 w-full').props('role=heading aria-level=2 tabindex=0')
                    
                    found = False
                    entries = app_data.get('reflection_log', [])
                    for entry in entries:
                        if f"| {user} |" in entry:
                         
                            ui.markdown(entry).classes('p-4 mb-4 bg-indigo-50 rounded-lg border-l-4 border-indigo-400 text-lg text-slate-800 shadow-sm')
                            found = True
                    
                    if not found:
                        ui.label("You haven't written any reflections yet.").classes('text-xl text-gray-500 italic mt-4')
                        ui.label("Go to a module and use the 'Write Reflection' tool in the menu.").classes('text-lg text-gray-400')
    @ui.page('/admin-export')
    def admin_export_page():
        if (app.storage.user.get('name') or '').lower() != 'admin':
            ui.label('Access restricted to admin.').classes('text-red-500 p-8 text-xl').props('role=alert')
            return
        main_layout("Research Export (Admin Only)")

        async def do_download_merged_csv():
            accessible_notify('Syncing & merging logs from all PCs and Cloud...', type_='info')
            csv_path, count = await run.io_bound(build_merged_research_csv)
            events_lbl.set_text(f"Merged events (all PCs + Cloud): {count}")
            accessible_notify(f'Exporting {count} merged events (CSV).', type_='success')
            ui.download(csv_path, filename='cosmo_all_research_logs.csv')

        async def do_download_merged_json():
            accessible_notify('Syncing & merging full JSON from all PCs and Cloud...', type_='info')
            json_path, ev_count, ai_count = await run.io_bound(build_merged_research_json)
            events_lbl.set_text(f"Merged events (all PCs + Cloud): {ev_count}")
            ai_lbl.set_text(f"Merged AI Tutor turns: {ai_count}")
            accessible_notify(f'Exporting {ev_count} events and {ai_count} AI turns (JSON).', type_='success')
            ui.download(json_path, filename='cosmo_all_research_data.json')

        with ui.card().classes('mx-auto mt-10 p-8 bg-white text-slate-900 max-w-xl gap-4').props('role=region aria-label="Admin research export panel"'):
            ui.label('Research Telemetry Export (All PCs + Cloud)').classes('text-2xl font-extrabold text-indigo-900').props('role=heading aria-level=1 tabindex=0')
            events_lbl = ui.label(f"Local buffered events: {len(app_data.get('research_log', []))}").classes('text-xl font-bold').props('aria-live=polite')
            ai_lbl = ui.label(f"Local AI Tutor turns: {len(app_data.get('ai_chat_log', []))}").classes('text-lg').props('aria-live=polite')
            aria_button('📊 Download Merged CSV (Excel - All PCs)', 'Download merged CSV research log from all computers', on_click=do_download_merged_csv).classes('!bg-green-600 hover:!bg-green-700 text-white font-bold w-full')
            aria_button('📦 Download Merged Full JSON (All PCs)', 'Download merged JSON data including AI chat logs and reflections from all computers', on_click=do_download_merged_json).classes('!bg-blue-600 hover:!bg-blue-700 text-white font-bold w-full')
'''
for i, title in enumerate(module_titles, 1):
                    with ui.card().classes(star_style).props(
                        f'role=button tabindex=0 aria-label="Go to module {i}: {title}"'
                    ).on('click', 
                        lambda i=i: (
                            ui.navigate.to(f'/module{i}'), 
                            ui.run_javascript("setTimeout(() => document.querySelector('h1, .title')?.focus(), 3600)")
                        )
                    ).on('keydown.enter', lambda i=i: (
                            ui.navigate.to(f'/module{i}'), 
                            ui.run_javascript("setTimeout(() => document.querySelector('h1, .title')?.focus(), 3600)")
                        )): 
                        ui.label(f'{i}').classes('text-6xl font-black text-yellow-600/30 absolute top-4')
                        ui.label(title).classes('text-2xl font-semibold text-slate-800 leading-tight')
                        '''