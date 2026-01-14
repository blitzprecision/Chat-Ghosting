import os
import libs.utils as utils
from models.network import construct_network
from libs.model import construct_model
from libs.shortlist import construct_shortlister
from libs.optim import construct_schedular, construct_optimizer
from libs.loss import construct_loss
import numpy as np


def train(model, args, pp=False):
    """Train the model with given data
    Arguments
    ----------
    model: DeepXML
        train this model (typically DeepXML model)
    params: NameSpace
        parameter of the model
    """
    # if checkpoint_file:
    #     model.load(checkpoint_file)

    # # Calculate remaining epochs
    # if checkpoint_file:
    #     args.num_epochs = 1
    # else:
    #     args.num_epochs = args.num_epochs
    
    trn_fname = {
        'f_features': args.trn_feat_fname,
        'f_label_features': args.lbl_feat_fname,
        'f_labels': args.trn_label_fname}
    val_fname = {
        'f_features': args.val_feat_fname,
        'f_label_features': args.lbl_feat_fname,
        'f_labels': args.val_label_fname}

    if pp:
        output = model.fit_pp(
        data_dir=args.data_dir,
        dataset=args.dataset,
        trn_fname=trn_fname,
        val_fname=val_fname,
        batch_type='doc',
        validate=True,
        result_dir=args.result_dir,
        model_dir=args.model_dir,
        sampling_params=utils.filter_params(args, 'sampling_'),
        max_len=args.max_length,
        feature_type=args.feature_type,
        label_type='sparse',
        use_amp=args.use_amp,
        freeze_encoder=args.freeze_encoder,
        validate_after=args.validate_after,
        filter_file_val=args.val_filter_fname,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size)
        model.save_pp(args.model_dir, args.model_fname)
    else:
        output = model.fit(
        data_dir=args.data_dir,
        dataset=args.dataset,
        trn_fname=trn_fname,
        val_fname=val_fname,
        batch_type='doc',
        validate=True,
        result_dir=args.result_dir,
        model_dir=args.model_dir,
        sampling_params=utils.filter_params(args, 'sampling_'),
        max_len=args.max_length,
        feature_type=args.feature_type,
        label_type='sparse',
        use_amp=args.use_amp,
        freeze_encoder=args.freeze_encoder,
        validate_after=args.validate_after,
        filter_file_val=args.val_filter_fname,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size)
        model.save(args.model_dir, args.model_fname)
    return output


def inference(model, args):
    """Predict the top-k labels for given test data
    Arguments
    ----------
    model: DeepXML
        train this model (typically DeepXML model)
    params: NameSpace
        parameter of the model
    """
    print("CALLLED INFERENCE")
    fname = {
        'f_features': args.tst_feat_fname,
        'f_label_features': args.lbl_feat_fname,
        'f_labels': args.tst_label_fname}

    predicted_labels, prediction_time, avg_prediction_time = model.predict(
        data_dir=args.data_dir,
        dataset=args.dataset,
        fname=fname,
        feature_type=args.feature_type,
        result_dir=args.result_dir,
        model_dir=args.model_dir,
        max_len=args.max_length,
        filter_map=args.filter_map,
        batch_size=args.batch_size*4)
    model.save(args.model_dir, args.model_fname)
    utils.save_predictions(
        preds=predicted_labels,
        result_dir=args.result_dir,
        valid_labels=None,
        num_samples=None,
        num_labels=None,
        prefix=args.pred_fname,
        get_fnames=["knn", "clf"])
    return predicted_labels, prediction_time, avg_prediction_time


def get_embeddings(model, args, _save=True):
    """Compute embeddings of given file

    Arguments
    ----------
    model: DeepXML
        train this model (typically DeepXML model)
    params: NameSpace
        parameter of the model
    """
    fname = {
        'f_features': args.feat_fname,
        'f_label_features': None,
        'f_labels': None}


    embeddings = model.get_embeddings(
        encoder=model.net.encode_document, # works for shared encoder for now
        data_dir=os.path.join(args.data_dir, args.dataset),
        fname=fname,
        data=None,
        num_workers=6,
        feature_type=args.feature_type,
        result_dir=args.result_dir,
        model_dir=args.model_dir,
        max_len=args.max_length,
        fname_out=None,
        use_intermediate=False,
        batch_size=args.batch_size)
    if _save:
        np.save(
            os.path.join(args.result_dir, args.fname_out),
            embeddings)
    return embeddings


def initialize(args, net):
    if args.init == 'intermediate':
        print("Loading intermediate representation.")
        net.load_intermediate_model(
            os.path.join(os.path.dirname(args.model_dir), "Z.pkl"))
    elif args.init == 'token_embeddings':
        print("Loading pre-trained token embeddings.")
        embeddings = utils.load_token_emeddings(
            data_dir=os.path.join(args.data_dir, args.dataset),
            embeddings=args.token_embeddings,
            feature_indices=args.feature_indices)
        net.initialize(embeddings)
        del embeddings
    elif args.init == 'auto':
        print("Automatic initialization.")
    else:  # trust the random init
        print("Random initialization.")
    return net


def main(args, save_intermediate=False):
    args.label_padding_index = args.num_labels
    print("Num Labels: ", args.num_labels)
    net = construct_network(args)
    initialize(args, net)
    print(f"\nModel parameters: {args}\n")
    net.to("cuda")
    shortlister = construct_shortlister(args)
    if args.mode == 'train_siamese':
        loss = construct_loss(args)
        optimizer = construct_optimizer(args, net)
        schedular = construct_schedular(args, optimizer)
        print("Model put to training")
        model = construct_model(
            args, net, loss, optimizer, schedular, shortlister)
        output = train(model, args)
        if args.save_intermediate:
            net.save_intermediate_model(
                os.path.join(os.path.dirname(args.model_dir), "Z.pkl"))
        # try:
        #     output = train(model, args)
        # except KeyboardInterrupt:
        #     print("Training interrupted. Saving intermediate model.")
        #     if args.save_intermediate:
        #         net.save_intermediate_model(
        #             os.path.join(os.path.dirname(args.model_dir), "Z.pkl"))
        #     raise  # Re-raise KeyboardInterrupt to exit gracefully
        # else:
        #     if args.save_intermediate:
        #         net.save_intermediate_model(
        #             os.path.join(os.path.dirname(args.model_dir), "Z.pkl"))

    elif args.mode == 'train_extreme':
        print("Current model path: ", args.model_dir)
        if save_intermediate:
            print("Intermediate Network Representation saving started...")
            loss = construct_loss(args)
            optimizer = construct_optimizer(args, net)
            schedular = construct_schedular(args, optimizer)
            
            checkpoint_files = [file for file in os.listdir(args.model_dir) if file.startswith("checkpoint_net_") and file.endswith(".pkl")]

            # Extract the numbers from the filenames
            checkpoint_numbers = [int(file[len("checkpoint_net_"):-4]) for file in checkpoint_files]

            if checkpoint_numbers:
                # Find the maximum number
                max_checkpoint_number = max(checkpoint_numbers)
                print("THE MAX CKPT IS: ", max_checkpoint_number)
                print("Intermediate siamese model saved")
                model = construct_model(
                    args, net, loss, optimizer, schedular, shortlister)
                
                print(args.model_dir, args.model_fname)
                
                if not os.path.exists(f"{args.model_dir}/model_network.pkl"):
                    model.load_checkpoint(
                        model_dir=args.model_dir, fname=args.model_fname, epoch=max_checkpoint_number)
                    
                    model.save(args.model_dir, args.model_fname)
                
                output = None
                
                if args.save_intermediate and not os.path.exists(os.path.dirname(args.model_dir)+"Z.pkl"):
                    net.save_intermediate_model(
                        os.path.join(os.path.dirname(args.model_dir), "Z.pkl"))
                
            else:
                print("No checkpoint files found in the folder. No Siamese training is done!!")
        else:
            print("No intermediate saving done and extreme training should start...")
            print(args)
            loss = construct_loss(args)
            optimizer = construct_optimizer(args, net)
            schedular = construct_schedular(args, optimizer)
            print("Model put to training")
            model = construct_model(
                args, net, loss, optimizer, schedular, shortlister)
            
            # check if folder is not empty
            # model.load_checkpoint(
            #     model_dir=args.model_dir, fname=args.model_fname, epoch=1)
            
            # model.save(args.model_dir, args.model_fname)
            
            output = train(model, args)
            # output = None
            
            if args.save_intermediate:
                net.save_intermediate_model(
                    os.path.join(os.path.dirname(args.model_dir), "Z.pkl"))

    elif args.mode == 'train_predict':
        if save_intermediate:
            args.mode = 'train_extreme'
            print("Model Network representation saving started...")
            print("MODEL DIR: ", args.model_dir)
            
            loss = construct_loss(args)
            optimizer = construct_optimizer(args, net)
            schedular = construct_schedular(args, optimizer)
            
            checkpoint_files = [file for file in os.listdir(args.model_dir) if file.startswith("checkpoint_net_") and file.endswith(".pkl")]

            # Extract the numbers from the filenames
            checkpoint_numbers = [int(file[len("checkpoint_net_"):-4]) for file in checkpoint_files]

            if checkpoint_numbers:
                # Find the maximum number
                max_checkpoint_number = max(checkpoint_numbers)
                print("THE MAX CKPT IS: ", max_checkpoint_number)
                print("Intermediate xc model saved")
                model = construct_model(
                    args, net, loss, optimizer, schedular, shortlister)
                
                print(args.model_dir, args.model_fname)
                
                if not os.path.exists(f"{args.model_dir}/model_network.pkl"):
                    model.load_checkpoint(
                        model_dir=args.model_dir, fname=args.model_fname, epoch=max_checkpoint_number)
                    
                    model.save(args.model_dir, args.model_fname)
                
                output = None                
            else:
                print("No checkpoint files found in the folder. No Siamese training is done!!")
                
            print("PP STEP FOR TRAIN_ANNS STARTED...")
            print(args)
            loss = construct_loss(args)
            optimizer = construct_optimizer(args, net)
            schedular = construct_schedular(args, optimizer)
            print("Model put to training")
            model = construct_model(
                args, net, loss, optimizer, schedular, shortlister)
            
            # check if folder is not empty
            # model.load_checkpoint(
            #     model_dir=args.model_dir, fname=args.model_fname, epoch=1)
            
            # model.save(args.model_dir, args.model_fname)
            
            output = train(model, args, pp=True)
            # output = None
            
            if args.save_intermediate:
                net.save_intermediate_model(
                    os.path.join(os.path.dirname(args.model_dir), "Z.pkl"))

            args.mode = 'train_predict'
        else:      
            model = construct_model(args, net, None, None, None, shortlister)
            model.load(args.model_dir, args.model_fname)
            output = inference(model, args)
    elif args.mode == 'encode':
        model = construct_model(args, net, None, None, None, shortlister)
        model.load(args.model_dir, args.model_fname)
        output = get_embeddings(model, args)
    else:
        raise NotImplementedError("")
    return output


if __name__ == "__main__":
    pass
