def count_keystrokes(df_reduced, raw_tst_file):
    # raw test file contains the entire utterance (with context in case of context data)
    # df reduced contains only those prefixes for which we have predictions (based on threshold)
    # output: get the (total_char_in_utterance - characters_typed)/total_char_in_utterance = saved_keystrokes
    
    saved_ks = []
    
    map = df.set_index('prefix')['prediction'].to_dict()
    
    
    
    
    
    
    
    