# Copyright (c) [2026] [Eleonora Panini - UniMoRe]. All rights reserved.
# This code is for portfolio purposes only and may not be copied, 
# distributed, or reused without written permission.
import uuid
from nicegui import ui, app
from core import app_data, save_data, load_data, log_research_event, ADMIN_RESET_CODE, mark_user_dirty, sync_users_from_cloud
from layout import aria_input, aria_button, accessible_notify


def create_auth_routes():

    @ui.page('/login')
    def login_page():
        ui.run_javascript("setTimeout(() => document.querySelector('h1, .title, .text-2xl')?.focus(), 300)")

        def try_login():
            uname = (username.value or '').strip()
            pwd = password.value or ''
            matched_key = next((k for k in app_data['users'] if k.lower() == uname.lower()), None)
            if not matched_key or app_data['users'].get(matched_key) != pwd:
                sync_users_from_cloud()
                matched_key = next((k for k in app_data['users'] if k.lower() == uname.lower()), None)
            if matched_key and app_data['users'].get(matched_key) == pwd:
                app.storage.user['name'] = matched_key
                app.storage.user['session_id'] = uuid.uuid4().hex[:8]
                app.storage.user['admin_unlock_m34'] = False
                log_research_event('session_start', 'auth', 'login', matched_key, immediate_cloud=True)
                if matched_key.lower() == 'admin':
                    admin_mode_dialog.open()
                else:
                    ui.navigate.to('/main')
            else:
                error_lbl.set_text('Invalid username or password.')
                error_lbl.set_visibility(True)
                accessible_notify('Invalid username or password', type_='warning')
                password.value = ""
                password.run_method('focus')

        def _enter_as_admin(unlock_m34: bool):
            app.storage.user['admin_unlock_m34'] = unlock_m34
            admin_mode_dialog.close()
            ui.navigate.to('/main')

        with ui.dialog() as admin_mode_dialog, ui.card().classes('p-6 min-w-[380px] max-w-md bg-slate-900 text-white border border-emerald-400/50 rounded-2xl gap-4').props('role=dialog aria-modal=true aria-label="Admin module visibility options"'):
            ui.label('🔐 Admin Access Mode').classes('text-2xl font-extrabold text-emerald-300').props('role=heading aria-level=2 tabindex=0')
            ui.label('Do you want to enable Modules 3 & 4 (Universe History & CMB, Redshift & Expansion) for this session?').classes('text-base text-slate-200 leading-relaxed')
            with ui.column().classes('w-full gap-3 mt-2'):
                aria_button(
                    '🔓 Yes — Show All Modules (1–4)',
                    'Enter with all four modules unlocked',
                    on_click=lambda: _enter_as_admin(True)
                ).classes('w-full !bg-green-600 hover:!bg-green-700 text-white font-bold py-2.5')
                aria_button(
                    '🔒 No — Student View (Modules 1–2 only)',
                    'Enter with Modules 3 and 4 locked as students see them',
                    on_click=lambda: _enter_as_admin(False)
                ).classes('w-full !bg-blue-600 hover:!bg-blue-700 text-white font-bold py-2.5')

        with ui.card().classes('absolute-center p-6 min-w-[340px]').props('role=region aria-label="Login Form"'):
            ui.label('Login').classes('text-2xl font-bold').props('role=heading aria-level=1 tabindex=0')
            error_lbl = ui.label('').classes('text-red-400 text-sm font-semibold').props('role=alert aria-live=assertive')
            error_lbl.set_visibility(False)

            username = aria_input('Username', "Insert the username").classes('w-full').on('keydown.enter', lambda: password.run_method('focus'))
            password = aria_input('Password', "Insert the password", password=True).classes('w-full').on('keydown.enter', try_login)
            aria_button('Login', "Log in", on_click=try_login).classes('w-full !bg-green-600 text-white mt-2')

            with ui.row().classes('items-center justify-between w-full gap-2 mt-3'):
                ui.link("Forgot / Change Password?", '/reset-password').classes('text-xs text-blue-300 underline')
                aria_button('Register', "Go to registration page", on_click=lambda: ui.navigate.to('/register')).classes('text-xs !bg-blue-600 text-white')

    @ui.page('/register')
    def register_page():
        ui.run_javascript("setTimeout(() => document.querySelector('h1, .title, .text-2xl')?.focus(), 300)")

        def do_register():
            uname = (new_user.value or '').strip()
            pwd = new_pass.value or ''

            if not uname or not pwd:
                reg_msg.set_text('Username and password are required.')
                reg_msg.set_visibility(True)
                accessible_notify('Username and password are required.', type_='warning')
                return

            sync_users_from_cloud()
            # Controllo case-insensitive (evita duplicati come "Mario" e "mario" o "Admin" e "admin")
            existing_lower = {k.lower() for k in app_data['users'].keys()}
            if uname.lower() in existing_lower:
                reg_msg.set_text(f'The username "{uname}" is already taken. Please choose another name or reset your password.')
                reg_msg.set_visibility(True)
                accessible_notify(f'Username "{uname}" is already registered! Choose another name.', type_='warning')
                new_user.run_method('focus')
                return

            app_data['users'][uname] = pwd
            mark_user_dirty(uname)
            save_data(immediate_cloud=True)
            accessible_notify('User registered! You can now log in.', type_='success')
            ui.navigate.to('/login')

        with ui.card().classes('absolute-center p-6 min-w-[360px]').props('role=region aria-label="Registration Form"'):
            ui.label('Register New Account').classes('text-2xl font-bold').props('role=heading aria-level=1 tabindex=0')
            reg_msg = ui.label('').classes('text-amber-400 text-sm font-semibold').props('role=alert aria-live=assertive')
            reg_msg.set_visibility(False)

            new_user = aria_input('New Username', "Insert the new username").classes('w-full')
            new_pass = aria_input('New Password', "Insert the new password", password=True).classes('w-full').on('keydown.enter', do_register)
            aria_button('Register', "Create a new account", on_click=do_register).classes('w-full !bg-green-600 text-white mt-2')
            ui.link("Back to Login", '/login').classes('mt-2 text-sm text-blue-300 underline')

    @ui.page('/reset-password')
    def reset_password_page():
        ui.run_javascript("setTimeout(() => document.querySelector('h1, .title, .text-2xl')?.focus(), 300)")

        def do_reset():
            uname = (target_user.value or '').strip()
            old_or_code = (auth_proof.value or '').strip()
            pwd1 = new_pwd.value or ''
            pwd2 = confirm_pwd.value or ''

            if not uname or not old_or_code or not pwd1:
                reset_msg.set_text('Please fill in all fields.')
                reset_msg.set_visibility(True)
                accessible_notify('Please fill in all fields.', type_='warning')
                return

            if pwd1 != pwd2:
                reset_msg.set_text('The two new passwords do not match.')
                reset_msg.set_visibility(True)
                accessible_notify('Passwords do not match.', type_='warning')
                return

            sync_users_from_cloud()
            # Ricerca username (anche se scritto con maiuscole diverse)
            matched_key = next((k for k in app_data['users'] if k.lower() == uname.lower()), None)
            if not matched_key:
                # Se è "admin" e non esiste ancora, permetti di crearlo col codice segreto
                if uname.lower() == 'admin' and old_or_code == ADMIN_RESET_CODE:
                    app_data['users']['admin'] = pwd1
                    mark_user_dirty('admin')
                    save_data(immediate_cloud=True)
                    accessible_notify('Admin password initialized! You can now log in.', type_='success')
                    ui.navigate.to('/login')
                    return
                reset_msg.set_text(f'User "{uname}" not found.')
                reset_msg.set_visibility(True)
                accessible_notify(f'User "{uname}" not found.', type_='warning')
                return

            # Regola di sicurezza:
            # - admin: richiede OBBLIGATORIAMENTE il codice segreto (ADMIN_RESET_CODE)
            # - altri utenti: basta la vecchia password OPPURE il codice docente (ADMIN_RESET_CODE)
            is_valid_proof = (
                old_or_code == ADMIN_RESET_CODE
                or (matched_key.lower() != 'admin' and app_data['users'].get(matched_key) == old_or_code)
            )
            if not is_valid_proof:
                msg = (
                    'Admin reset requires the secret Teacher Reset Code.'
                    if matched_key.lower() == 'admin'
                    else 'Wrong old password or Teacher Reset Code.'
                )
                reset_msg.set_text(msg)
                reset_msg.set_visibility(True)
                accessible_notify(msg, type_='error')
                return

            app_data['users'][matched_key] = pwd1
            mark_user_dirty(matched_key)
            save_data(immediate_cloud=True)
            log_research_event('password_changed', 'auth', 'reset', matched_key, immediate_cloud=True)
            accessible_notify(f'Password updated for "{matched_key}"! Please log in.', type_='success')
            ui.navigate.to('/login')

        with ui.card().classes('absolute-center p-6 min-w-[380px]').props('role=region aria-label="Change or Reset Password Form"'):
            ui.label('Change / Reset Password').classes('text-2xl font-bold').props('role=heading aria-level=1 tabindex=0')
            ui.label('Enter your current password, or ask your teacher for the Reset Code if you forgot it.').classes('text-xs text-slate-300 mb-2')
            reset_msg = ui.label('').classes('text-red-400 text-sm font-semibold').props('role=alert aria-live=assertive')
            reset_msg.set_visibility(False)

            target_user = aria_input('Username', "Insert the username to reset").classes('w-full')
            auth_proof = aria_input('Current Password or Teacher Reset Code', "Insert current password or teacher reset code", password=True).classes('w-full')
            new_pwd = aria_input('New Password', "Insert new password", password=True).classes('w-full')
            confirm_pwd = aria_input('Confirm New Password', "Confirm new password", password=True).classes('w-full').on('keydown.enter', do_reset)

            aria_button('Update Password', "Save new password", on_click=do_reset).classes('w-full !bg-green-600 text-white mt-2')
            ui.link("Back to Login", '/login').classes('mt-2 text-sm text-blue-300 underline')

    @ui.page('/')
    def index_page():
        if not app.storage.user.get('name'):
            ui.navigate.to('/login')
        else:
            ui.navigate.to('/main')