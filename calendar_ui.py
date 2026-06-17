            with gr.Tab("Calendar Sync"):
                gr.Markdown("### 📅 Smart Calendar Sync + Auto Meeting Detection")
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("#### Connect Calendar")
                        connect_google_btn = gr.Button("🔗 Connect Google Calendar", variant="primary")
                        connect_outlook_btn = gr.Button("🔗 Connect Outlook Calendar", variant="primary")
                        conn_status_txt = gr.Textbox(label="Connection Status", value="Checking...", interactive=False)
                        
                        gr.Markdown("#### Settings")
                        auto_start_toggle = gr.Checkbox(label="Auto-start on meeting time", value=True)
                        reminders_output = gr.Textbox(label="Upcoming Reminders", lines=3, interactive=False)
                        
                    with gr.Column(scale=2):
                        gr.Markdown("#### Calendar Dashboard")
                        dashboard_stats = gr.Markdown("**Upcoming Meetings:** 0 | **Completed Meetings:** 0")
                        
                        gr.Markdown("#### Upcoming Meetings")
                        upcoming_md = gr.Markdown("Fetching...")
                        
                        gr.Markdown("#### Start Linked Meeting")
                        with gr.Row():
                            linked_meeting_id = gr.Textbox(label="Enter Meeting ID (from table)", scale=1)
                            start_linked_btn = gr.Button("Start Live Summary", variant="primary", scale=1)
                            
                # Auto-refresh timer
                timer = gr.Timer(value=60, active=True)
                
                # Handlers for Calendar Sync
                def handle_google_auth():
                    return auth_google_calendar()
                def handle_outlook_auth():
                    return auth_outlook_calendar()
                    
                connect_google_btn.click(fn=handle_google_auth, outputs=[conn_status_txt])
                connect_outlook_btn.click(fn=handle_outlook_auth, outputs=[conn_status_txt])
                
                def timer_tick(auto_start):
                    # returns upcoming_md, reminders, autostart_url, autostart_title, autostart_id
                    up_md, rem, url, title, evt_id = check_reminders_and_autostart(auto_start)
                    stats = get_calendar_dashboard_stats()
                    status = get_connection_status()
                    
                    return up_md, rem, stats, status
                    
                timer.tick(fn=timer_tick, inputs=[auto_start_toggle], outputs=[upcoming_md, reminders_output, dashboard_stats, conn_status_txt])
                
                def manual_start_linked(evt_id, w_model, l_model):
                    # Find url from DB
                    conn = get_db_conn()
                    c = conn.cursor()
                    c.execute("SELECT meeting_link, title FROM calendar_events WHERE id=?", (evt_id,))
                    row = c.fetchone()
                    conn.close()
                    url = row[0] if row else ""
                    global tracking_state
                    tracking_state["calendar_event_id"] = evt_id
                    start_live_tracking(url, w_model, l_model)
                    return "Switching to Live Meeting Assistant..."
                    
                start_linked_btn.click(
                    fn=manual_start_linked,
                    inputs=[linked_meeting_id, whisper_model, llm_model],
                    outputs=[reminders_output]
                )
