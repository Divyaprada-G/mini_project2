import streamlit as st

def load_user_profile():
    st.markdown("### 👤 User Profile")
    
    if 'user_name' not in st.session_state:
        st.session_state.user_name = "Farmer"
    
    if 'user_location' not in st.session_state:
        st.session_state.user_location = "Tumkur"
    
    with st.expander("Profile Settings", expanded=False):
        user_name = st.text_input(
            "Name",
            value=st.session_state.user_name,
            key="profile_name_input"
        )
        
        user_location = st.selectbox(
            "Location",
            ["Tumkur", "Tiptur", "Kunigal", "Sira", "Pavagada", "Madhugiri", "Koratagere", "Gubbi", "Turuvekere", "C.N.Halli"],
            index=0,
            key="profile_location_input"
        )
        
        if st.button("Save Profile", use_container_width=True):
            st.session_state.user_name = user_name
            st.session_state.user_location = user_location
            st.success("Profile updated!")
    
    st.markdown(f"**Welcome, {st.session_state.user_name}!**")
    st.markdown(f"📍 {st.session_state.user_location}")
    st.divider()
